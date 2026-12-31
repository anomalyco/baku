//! Deterministic, allocation-bounded emitter seeding for liquid particles and gas voxels.
//!
//! Both emitter kinds are pure CPU data. They validate their geometry and parameters strictly
//! (rejecting NaN, Inf, zero/negative extents, and self-intersecting rings), never panic, and never
//! produce non-finite values.
//!
//! Liquid seeding uses a stratified jittered lattice driven by a stateless `splitmix64` hash, so a
//! given `(emitter, frame, seed)` always produces the exact same particle set regardless of thread
//! count or call order. Gas emitters are packed into the 64-byte [`GpuGasEmitter`] consumed by
//! `gas_advect.wgsl` (shape codes `0 = Sphere, 1 = Box, 2 = Cylinder, 3 = Jet`).

use std::collections::HashMap;
use std::f32::consts::TAU;
use std::f64::consts::PI as PI64;

use serde::{Deserialize, Serialize};

use crate::config::{DomainConfig, SolverMode};
use crate::error::{FluidError, FluidResult};
use crate::transform::DomainTransform;
use crate::types::{GpuGasEmitter, GpuParticle};

/// Smallest accepted geometric extent (radius, height, half extent) in meters.
const MIN_EXTENT_M: f32 = 1.0e-4;
/// Largest accepted geometric extent in meters.
const MAX_EXTENT_M: f32 = 1.0e4;
/// Largest accepted absolute world coordinate in meters.
const MAX_COORD_M: f32 = 1.0e6;
/// Largest accepted emitter speed tunable in m/s.
const MAX_SPEED_MPS: f32 = 1.0e4;
/// Active bit written into `GpuParticle::c2_flags.w` (bitcast `u32`, bit 0 = active).
const PARTICLE_FLAG_ACTIVE: u32 = 1;
/// Liquid jet seeding stub length measured in nozzle radii.
const JET_STUB_RADII: f32 = 2.0;
/// Gas jet plume extent measured in nozzle radii (encoded into `extents_rate.xyz`).
const GAS_JET_PLUME_RADII: f32 = 4.0;
/// `gas_advect.wgsl` clamps stored temperature to this value (Kelvin).
const MAX_TEMPERATURE_K: f32 = 8000.0;
/// Degenerate triangle area threshold in m^2.
const MIN_TRIANGLE_AREA_M2: f64 = 1.0e-12;

/// Independent hash channels used for the stratified jitter of each parametric axis.
const JITTER_CHANNEL_A: u64 = 0x9E37_79B9_7F4A_7C15;
const JITTER_CHANNEL_B: u64 = 0xD1B5_4A32_D192_ED03;
const JITTER_CHANNEL_C: u64 = 0xC2B2_AE3D_27D4_EB4F;
const JITTER_CHANNEL_D: u64 = 0x1656_67B1_9E37_79F9;

// ---------------------------------------------------------------------------------------------
// Liquid emitters
// ---------------------------------------------------------------------------------------------

/// Analytic volume or surface from which liquid particles are seeded.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum LiquidEmitterShape {
    /// Solid ball.
    Sphere {
        /// World-space center (m).
        center: [f32; 3],
        /// Ball radius (m), `> 0`.
        radius: f32,
    },
    /// Axis-aligned box.
    Box {
        /// World-space minimum corner (m).
        min: [f32; 3],
        /// World-space maximum corner (m), strictly greater than `min` on every axis.
        max: [f32; 3],
    },
    /// Solid cylinder with its axis along world +Y, centered on `center`.
    Cylinder {
        /// World-space centroid (m).
        center: [f32; 3],
        /// Cross-section radius (m), `> 0`.
        radius: f32,
        /// Total height along +Y (m), `> 0`.
        height: f32,
    },
    /// Nozzle stub: a cylinder of length `2 * radius` starting at `origin` along `direction`.
    Jet {
        /// Nozzle mouth center (m).
        origin: [f32; 3],
        /// Non-zero ejection axis; normalized internally.
        direction: [f32; 3],
        /// Nozzle radius (m), `> 0`.
        radius: f32,
    },
    /// Solid torus lying in the plane perpendicular to the domain's up axis (`-gravity`).
    ///
    /// Seeded particles receive `radial * outward_speed + up * upward_speed` on top of the
    /// emitter's `initial_velocity`, which models a crown splash rim.
    CrownRing {
        /// Ring center (m).
        center: [f32; 3],
        /// Distance from the ring center to the tube centerline (m), `> 0`.
        major_radius: f32,
        /// Tube radius (m), in `(0, major_radius]`.
        tube_radius: f32,
        /// Outward radial speed (m/s).
        outward_speed: f32,
        /// Upward speed along `-gravity` (m/s).
        upward_speed: f32,
    },
    /// Thin splat disc lying in a wall plane, ejecting away from the wall.
    WallSplat {
        /// Center of the impact footprint on the wall (m).
        origin: [f32; 3],
        /// Outward wall normal (non-zero); normalized internally.
        target_normal: [f32; 3],
        /// Splat footprint radius (m), `> 0`.
        radius: f32,
        /// Ejection speed away from the wall (m/s), `>= 0`.
        speed: f32,
        /// Half-angle of the ejection cone around the wall normal (rad), in `[0, PI/2]`.
        spread_angle_rad: f32,
    },
    /// Triangle soup; particles are area-weighted across the triangles.
    MeshSurface {
        /// World-space vertices (m); at least 3, all finite.
        vertices: Vec<[f32; 3]>,
        /// Triangle indices; every index must be `< vertices.len()`.
        triangles: Vec<[u32; 3]>,
    },
}

impl LiquidEmitterShape {
    /// Validate extents, finiteness, and mesh topology.
    pub fn validate(&self) -> FluidResult<()> {
        match self {
            Self::Sphere { center, radius } => {
                check_coord("sphere.center", *center)?;
                check_range("sphere.radius", *radius, MIN_EXTENT_M, MAX_EXTENT_M)?;
            }
            Self::Box { min, max } => {
                check_coord("box.min", *min)?;
                check_coord("box.max", *max)?;
                for axis in 0..3 {
                    let extent = max[axis] - min[axis];
                    if !extent.is_finite() || extent < MIN_EXTENT_M {
                        return Err(FluidError::InvalidConfig(format!(
                            "box extent along axis {axis} = {extent} m must be >= {MIN_EXTENT_M} m (min = {}, max = {})",
                            min[axis], max[axis]
                        )));
                    }
                    if extent > MAX_EXTENT_M {
                        return Err(FluidError::InvalidConfig(format!(
                            "box extent along axis {axis} = {extent} m must be <= {MAX_EXTENT_M} m"
                        )));
                    }
                }
            }
            Self::Cylinder {
                center,
                radius,
                height,
            } => {
                check_coord("cylinder.center", *center)?;
                check_range("cylinder.radius", *radius, MIN_EXTENT_M, MAX_EXTENT_M)?;
                check_range("cylinder.height", *height, MIN_EXTENT_M, MAX_EXTENT_M)?;
            }
            Self::Jet {
                origin,
                direction,
                radius,
            } => {
                check_coord("jet.origin", *origin)?;
                check_direction("jet.direction", *direction)?;
                check_range("jet.radius", *radius, MIN_EXTENT_M, MAX_EXTENT_M)?;
            }
            Self::CrownRing {
                center,
                major_radius,
                tube_radius,
                outward_speed,
                upward_speed,
            } => {
                check_coord("crown_ring.center", *center)?;
                check_range(
                    "crown_ring.major_radius",
                    *major_radius,
                    MIN_EXTENT_M,
                    MAX_EXTENT_M,
                )?;
                check_range(
                    "crown_ring.tube_radius",
                    *tube_radius,
                    MIN_EXTENT_M,
                    *major_radius,
                )?;
                check_range(
                    "crown_ring.outward_speed",
                    *outward_speed,
                    -MAX_SPEED_MPS,
                    MAX_SPEED_MPS,
                )?;
                check_range(
                    "crown_ring.upward_speed",
                    *upward_speed,
                    -MAX_SPEED_MPS,
                    MAX_SPEED_MPS,
                )?;
            }
            Self::WallSplat {
                origin,
                target_normal,
                radius,
                speed,
                spread_angle_rad,
            } => {
                check_coord("wall_splat.origin", *origin)?;
                check_direction("wall_splat.target_normal", *target_normal)?;
                check_range("wall_splat.radius", *radius, MIN_EXTENT_M, MAX_EXTENT_M)?;
                check_range("wall_splat.speed", *speed, 0.0, MAX_SPEED_MPS)?;
                check_range(
                    "wall_splat.spread_angle_rad",
                    *spread_angle_rad,
                    0.0,
                    std::f32::consts::FRAC_PI_2,
                )?;
            }
            Self::MeshSurface {
                vertices,
                triangles,
            } => {
                if vertices.len() < 3 {
                    return Err(FluidError::InvalidGeometry(format!(
                        "mesh emitter needs at least 3 vertices (got {})",
                        vertices.len()
                    )));
                }
                if triangles.is_empty() {
                    return Err(FluidError::InvalidGeometry(
                        "mesh emitter needs at least one triangle".into(),
                    ));
                }
                for (vertex_index, vertex) in vertices.iter().enumerate() {
                    for (axis, value) in vertex.iter().enumerate() {
                        if !value.is_finite() || value.abs() > MAX_COORD_M {
                            return Err(FluidError::InvalidGeometry(format!(
                                "mesh vertex {vertex_index} axis {axis} = {value} is not a finite world coordinate"
                            )));
                        }
                    }
                }
                let mut usable = 0usize;
                for (triangle_index, triangle) in triangles.iter().enumerate() {
                    for &index in triangle {
                        if index as usize >= vertices.len() {
                            return Err(FluidError::InvalidGeometry(format!(
                                "mesh triangle {triangle_index} references vertex {index} but only {} vertices exist",
                                vertices.len()
                            )));
                        }
                    }
                    if triangle_area(vertices, *triangle)
                        .is_some_and(|area| area > MIN_TRIANGLE_AREA_M2)
                    {
                        usable += 1;
                    }
                }
                if usable == 0 {
                    return Err(FluidError::InvalidGeometry(
                        "mesh emitter has no non-degenerate triangle (all areas are zero)".into(),
                    ));
                }
            }
        }
        Ok(())
    }

    /// Number of particles requested by this shape at `dx` meters per cell.
    fn desired_count(&self, dx: f64, particles_per_cell: f64, mesh_area: f64) -> f64 {
        let cell_volume = dx * dx * dx;
        let cell_area = dx * dx;
        let count = match self {
            Self::Sphere { radius, .. } => {
                let r = f64::from(*radius);
                4.0 / 3.0 * PI64 * r * r * r / cell_volume * particles_per_cell
            }
            Self::Box { min, max } => {
                let extents = [
                    f64::from(max[0] - min[0]),
                    f64::from(max[1] - min[1]),
                    f64::from(max[2] - min[2]),
                ];
                extents[0] * extents[1] * extents[2] / cell_volume * particles_per_cell
            }
            Self::Cylinder { radius, height, .. } => {
                let r = f64::from(*radius);
                PI64 * r * r * f64::from(*height) / cell_volume * particles_per_cell
            }
            Self::Jet { radius, .. } => {
                let r = f64::from(*radius);
                2.0 * PI64 * r * r * r / cell_volume * particles_per_cell
            }
            Self::CrownRing {
                major_radius,
                tube_radius,
                ..
            } => {
                let major = f64::from(*major_radius);
                let tube = f64::from(*tube_radius);
                2.0 * PI64 * PI64 * major * tube * tube / cell_volume * particles_per_cell
            }
            Self::WallSplat { radius, .. } => {
                let r = f64::from(*radius);
                PI64 * r * r / cell_area * particles_per_cell
            }
            Self::MeshSurface { .. } => mesh_area / cell_area * particles_per_cell,
        };
        if count.is_finite() {
            count.max(0.0)
        } else {
            0.0
        }
    }
}

/// One state of a keyed `Jet` nozzle. A channel a key leaves out is
/// interpolated between the keys that carry it, and stays at the emitter's
/// own value when none does. Frames count as collider keys do: integer `f`
/// is the end of the step that produces frame `f`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EmitterKeyframe {
    pub frame: i32,
    /// Nozzle mouth center (m).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<[f32; 3]>,
    /// Ejection axis; normalized after interpolation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub direction: Option<[f32; 3]>,
    /// Nozzle radius (m).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radius: Option<f32>,
    /// Speed along the interpolated direction (m/s). An emitter keys either
    /// this or `initial_velocity`, not both.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speed: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial_velocity: Option<[f32; 3]>,
    /// Half-angle of the cone the jet opens into (rad): the rim leaves at
    /// this angle to the axis, the centre along it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spread: Option<f32>,
    /// Turbulence the jet carries out of the nozzle: rms lateral velocity
    /// as a share of its speed. It is frozen into the column, so lumps,
    /// sheets and ligaments work their way out of it downstream.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turbulence: Option<f32>,
    /// Size of the largest eddies (m); the nozzle radius when not keyed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turbulence_scale: Option<f32>,
}

/// A jet nozzle at one instant.
#[derive(Debug, Clone, Copy)]
struct Nozzle {
    origin: [f32; 3],
    axis: [f32; 3],
    radius: f32,
    velocity: [f32; 3],
    spread: f32,
    turbulence: f32,
    eddy: f32,
}

impl Nozzle {
    fn lerp(self, other: Self, t: f32) -> Self {
        let mix = |a: [f32; 3], b: [f32; 3]| std::array::from_fn(|k| a[k] + (b[k] - a[k]) * t);
        let scalar = |a: f32, b: f32| a + (b - a) * t;
        Self {
            origin: mix(self.origin, other.origin),
            axis: normalize_or(mix(self.axis, other.axis), self.axis),
            radius: scalar(self.radius, other.radius),
            velocity: mix(self.velocity, other.velocity),
            spread: scalar(self.spread, other.spread),
            turbulence: scalar(self.turbulence, other.turbulence),
            eddy: scalar(self.eddy, other.eddy),
        }
    }

    /// Position on the mouth and cone/eddy contribution to the exit
    /// velocity. `run` locates the frozen turbulence in the column.
    fn launch(self, [a, b]: [f32; 2], speed: f32, run: f32, salt: u64) -> ([f32; 3], [f32; 3]) {
        let (u, v) = orthonormal_basis(self.axis);
        let point = std::array::from_fn(|k| self.origin[k] + self.radius * (a * u[k] + b * v[k]));
        // The rim leaves at the spread angle. Turbulence is a field
        // frozen into the column: lateral coordinates in the nozzle
        // and the length that has left it so far.
        let mut lateral = [a * self.spread.tan(), b * self.spread.tan(), 0.];
        if self.turbulence > 0. {
            let q = [a * self.radius, b * self.radius, -run].map(|x| x / self.eddy);
            let e = eddies(q, salt);
            lateral = [
                lateral[0] + self.turbulence * e[0],
                lateral[1] + self.turbulence * e[1],
                0.5 * self.turbulence * e[2],
            ];
        }
        let extra: [f32; 3] = std::array::from_fn(|k| {
            speed * (lateral[0] * u[k] + lateral[1] * v[k] + lateral[2] * self.axis[k])
        });

        (point, extra)
    }
}

/// Smooth vector noise on a unit lattice, each component in -1..1.
fn lattice_noise(p: [f32; 3], salt: u64) -> [f32; 3] {
    let cell = p.map(f32::floor);
    let t: [f32; 3] = std::array::from_fn(|k| {
        let f = p[k] - cell[k];
        f * f * (3. - 2. * f)
    });
    let mut out = [0.; 3];
    for corner in 0..8_usize {
        let mut weight = 1.;
        let mut key = salt;
        for k in 0..3 {
            let bit = (corner >> k) & 1;
            weight *= if bit == 1 { t[k] } else { 1. - t[k] };
            let site = (cell[k] as i64 + bit as i64) as u64;
            key = splitmix64(key ^ site.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        }
        for (c, value) in out.iter_mut().enumerate() {
            *value += weight * (2. * unit_from_bits(splitmix64(key.wrapping_add(c as u64))) - 1.);
        }
    }
    out
}

/// Two octaves of [`lattice_noise`], scaled so that the first two
/// components together have a root mean square of one.
fn eddies(p: [f32; 3], salt: u64) -> [f32; 3] {
    let coarse = lattice_noise(p, salt);
    let fine = lattice_noise(p.map(|x| 2. * x + 17.3), salt ^ 0x5bd1_e995);
    std::array::from_fn(|k| EDDY_GAIN * (coarse[k] + 0.5 * fine[k]))
}

const EDDY_GAIN: f32 = 1.84;

/// A liquid (APIC/MLS-MPM) particle source.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LiquidEmitter {
    /// Keys of a moving `Jet`: origin, direction, radius and speed over
    /// time. The plug of each frame is sheared along them, so a nozzle that
    /// sweeps draws a curve, not a fan of straight sticks.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub keyframes: Vec<EmitterKeyframe>,
    /// Optional per-emitter recipe. A bare preset name is also accepted.
    #[serde(
        default,
        alias = "preset",
        deserialize_with = "crate::phase::parse_phase",
        skip_serializing_if = "Option::is_none"
    )]
    pub phase: Option<crate::PhaseConfig>,
    /// Stable, non-empty identifier used in logs, presets, and serialized sessions.
    pub id: String,
    /// Sampling volume or surface.
    pub shape: LiquidEmitterShape,
    /// Base velocity added to every seeded particle (m/s).
    pub initial_velocity: [f32; 3],
    /// `true` emits on every frame in the window; `false` emits a single burst on `start_frame`.
    pub continuous: bool,
    /// Seeded particles per voxel of volume (or per voxel of surface for mesh/splat shapes).
    pub particles_per_cell: u32,
    /// First frame (inclusive) that emits.
    pub start_frame: u32,
    /// Last frame (inclusive) that emits; `None` means unbounded.
    pub end_frame: Option<u32>,
    /// Fraction of each stratum that is randomly jittered: `0` = regular lattice, `1` = full stratum.
    pub jitter: f32,
    /// Master switch; a disabled emitter never seeds particles.
    pub enabled: bool,
}

impl LiquidEmitter {
    /// Validate the identifier, shape, velocity, jitter, particle budget, and frame window.
    pub fn validate(&self) -> FluidResult<()> {
        check_emitter_id("liquid emitter", &self.id)?;
        self.shape.validate()?;
        check_coord("initial_velocity", self.initial_velocity)?;
        let speed = vec_norm(self.initial_velocity);
        if speed > MAX_SPEED_MPS {
            return Err(FluidError::InvalidConfig(format!(
                "initial_velocity magnitude {speed} m/s exceeds {MAX_SPEED_MPS} m/s"
            )));
        }
        if self.particles_per_cell == 0 {
            return Err(FluidError::InvalidConfig(
                "particles_per_cell must be >= 1".into(),
            ));
        }
        check_range("jitter", self.jitter, 0.0, 1.0)?;
        self.validate_keys()?;
        if let Some(end) = self.end_frame
            && end < self.start_frame
        {
            return Err(FluidError::InvalidConfig(format!(
                "end_frame = {end} must be >= start_frame = {}",
                self.start_frame
            )));
        }
        Ok(())
    }

    fn validate_keys(&self) -> FluidResult<()> {
        if self.keyframes.is_empty() {
            return Ok(());
        }
        let id = &self.id;
        if !matches!(self.shape, LiquidEmitterShape::Jet { .. }) {
            return Err(FluidError::InvalidConfig(format!(
                "{id}: keyframes move a jet nozzle; use shape Jet"
            )));
        }
        let (mut speed, mut velocity) = (false, false);
        for (i, k) in self.keyframes.iter().enumerate() {
            if i > 0 && k.frame <= self.keyframes[i - 1].frame {
                return Err(FluidError::InvalidConfig(format!(
                    "{id}: keyframes must be strictly increasing (frame {})",
                    k.frame
                )));
            }
            if let Some(origin) = k.origin {
                check_coord("keyframe.origin", origin)?;
            }
            if let Some(direction) = k.direction {
                check_direction("keyframe.direction", direction)?;
            }
            if let Some(radius) = k.radius {
                check_range("keyframe.radius", radius, MIN_EXTENT_M, MAX_EXTENT_M)?;
            }
            if let Some(s) = k.speed {
                check_range("keyframe.speed", s, 0.0, MAX_SPEED_MPS)?;
            }
            if let Some(v) = k.initial_velocity {
                check_coord("keyframe.initial_velocity", v)?;
                check_range("keyframe.initial_velocity", vec_norm(v), 0.0, MAX_SPEED_MPS)?;
            }
            if let Some(spread) = k.spread {
                check_range("keyframe.spread", spread, 0.0, 1.2)?;
            }
            if let Some(turbulence) = k.turbulence {
                check_range("keyframe.turbulence", turbulence, 0.0, 1.0)?;
            }
            if let Some(scale) = k.turbulence_scale {
                check_range(
                    "keyframe.turbulence_scale",
                    scale,
                    MIN_EXTENT_M,
                    MAX_EXTENT_M,
                )?;
            }
            speed |= k.speed.is_some();
            velocity |= k.initial_velocity.is_some();
        }
        if speed && velocity {
            return Err(FluidError::InvalidConfig(format!(
                "{id}: key either speed (along the keyed direction) or initial_velocity, not both"
            )));
        }
        Ok(())
    }

    /// One keyed channel at source time `t`: linear between the keys that
    /// carry it, held before the first and after the last.
    fn channel<const N: usize>(
        &self,
        t: f64,
        pick: impl Fn(&EmitterKeyframe) -> Option<[f32; N]>,
    ) -> Option<[f32; N]> {
        let mut before: Option<(f64, [f32; N])> = None;
        for k in &self.keyframes {
            let Some(value) = pick(k) else { continue };
            let frame = f64::from(k.frame);
            if frame >= t {
                return Some(match before {
                    Some((f0, v0)) => {
                        let u = ((t - f0) / (frame - f0)) as f32;
                        std::array::from_fn(|i| v0[i] + (value[i] - v0[i]) * u)
                    }
                    None => value,
                });
            }
            before = Some((frame, value));
        }
        before.map(|(_, value)| value)
    }

    /// The nozzle of a jet at source time `t` (frames).
    fn nozzle(&self, t: f64) -> Option<Nozzle> {
        let LiquidEmitterShape::Jet {
            origin,
            direction,
            radius,
        } = self.shape
        else {
            return None;
        };
        let axis = normalize_or(
            self.channel(t, |k| k.direction).unwrap_or(direction),
            [0., 0., 1.],
        );
        let scalar = |pick: fn(&EmitterKeyframe) -> Option<f32>| {
            self.channel(t, |k| pick(k).map(|x| [x])).map(|x| x[0])
        };
        let radius = scalar(|k| k.radius).unwrap_or(radius);
        Some(Nozzle {
            origin: self.channel(t, |k| k.origin).unwrap_or(origin),
            axis,
            radius,
            spread: scalar(|k| k.spread).unwrap_or(0.),
            turbulence: scalar(|k| k.turbulence).unwrap_or(0.),
            eddy: scalar(|k| k.turbulence_scale).unwrap_or(radius),
            velocity: match self.channel(t, |k| k.speed.map(|s| [s])) {
                Some([speed]) => axis.map(|a| a * speed),
                None => self
                    .channel(t, |k| k.initial_velocity)
                    .unwrap_or(self.initial_velocity),
            },
        })
    }

    /// This emitter as it stands at source time `t`, without its keys.
    pub fn at(&self, t: f64) -> Self {
        let mut still = self.clone();
        if let (false, Some(n)) = (self.keyframes.is_empty(), self.nozzle(t)) {
            still.shape = LiquidEmitterShape::Jet {
                origin: n.origin,
                direction: n.axis,
                radius: n.radius,
            };
            still.initial_velocity = n.velocity;
            still.keyframes.clear();
        }
        still
    }

    /// Whether this emitter seeds particles on `frame` (before domain clipping).
    pub fn is_active(&self, frame: u32) -> bool {
        self.enabled
            && frame_in_window(self.start_frame, self.end_frame, frame)
            && (self.continuous || frame == self.start_frame)
    }

    /// Seeded after the step of its frame when the domain asks for a lip inlet.
    pub fn at_lip(&self, domain: &DomainConfig) -> bool {
        domain.liquid.lip_inlet
            && self.continuous
            && matches!(self.shape, LiquidEmitterShape::Jet { .. })
    }

    /// Seed particles for `frame` into `domain`, returning at most `max_to_emit` particles.
    ///
    /// Sampling is a stratified jittered lattice over the shape's natural parametrization:
    /// volumetric shapes sample `volume / dx^3 * particles_per_cell` cells, while
    /// [`LiquidEmitterShape::WallSplat`] and [`LiquidEmitterShape::MeshSurface`] sample
    /// `area / dx^2 * particles_per_cell` surface cells. Positions farther than half a voxel
    /// outside the domain AABB are discarded; positions inside are snapped into the AABB.
    /// Velocities are clamped to `domain.max_speed`.
    pub fn emit_particles(
        &self,
        domain: &DomainConfig,
        frame: u32,
        seed: u64,
        max_to_emit: usize,
    ) -> FluidResult<Vec<GpuParticle>> {
        self.emit_substep(domain, frame, seed, max_to_emit, 0, 1)
    }

    /// Emit the part of a V6 lip inlet born during zero-based CFL interval
    /// `substep`, positioned at its end. Use the same seed and *frame*
    /// budget for every interval. Splitting the frame changes neither the
    /// birth events nor their positions on the mouth. Other sources only
    /// support the whole frame (`0, 1`).
    pub fn emit_substep(
        &self,
        domain: &DomainConfig,
        frame: u32,
        seed: u64,
        max_to_emit: usize,
        substep: u32,
        substeps: u32,
    ) -> FluidResult<Vec<GpuParticle>> {
        self.validate()?;
        let stream = domain.liquid.v6 && self.at_lip(domain);
        if substep >= substeps || (substeps > 1 && !stream) {
            return Err(FluidError::InvalidConfig(
                "expected a valid substep interval of a V6 lip inlet".into(),
            ));
        }
        let geometry = DomainGeometry::new(domain, self.particles_per_cell)?;
        if max_to_emit == 0 || !self.is_active(frame) {
            return Ok(Vec::new());
        }

        // Treat the prescribed velocity as nozzle-relative. Integrating
        // successive cumulative budgets rather than independently rounding
        // counts carries fractional marker debt across ticks. Rejection
        // does not turn into an unphysical catch-up burst.
        // The plug of this tick ends at the nozzle of source time frame + 1.
        let now = f64::from(frame) + 1.;
        if self.continuous
            && (domain.liquid.metered_inlet || domain.liquid.lip_inlet)
            && let Some(mid) = self.nozzle(now - 0.5)
        {
            // A keyed nozzle is sampled along the tick: the marker a
            // fraction `a` of the plug downstream left it `a` frames ago.
            const SPANS: usize = 16;
            let keyed: Vec<Nozzle> = if self.keyframes.is_empty() {
                Vec::new()
            } else {
                (0..=SPANS)
                    .filter_map(|i| self.nozzle(now - i as f64 / SPANS as f64))
                    .collect()
            };
            let along = |n: &Nozzle| {
                let v = geometry.limit_velocity(n.velocity);
                (v[0] * n.axis[0] + v[1] * n.axis[1] + v[2] * n.axis[2]).max(0.)
            };
            let Nozzle {
                origin,
                axis,
                radius,
                ..
            } = mid;
            let speed = along(&mid);
            let length = speed * domain.frame_dt();
            let per_tick = std::f64::consts::PI * f64::from(radius).powi(2) * f64::from(length)
                / f64::from(geometry.rest_volume);
            let elapsed = f64::from(frame - self.start_frame);
            let n = (((elapsed + 1.) * per_tick).round() - (elapsed * per_tick).round()) as usize;
            let count = n.min(max_to_emit).min(geometry.capacity);
            if count == 0 {
                return Ok(Vec::new());
            }
            let ctx = SeedCtx {
                seed,
                jitter: self.jitter,
                mass: geometry.mass_for(self.particles_per_cell),
            };
            // The eddies belong to the emitter, not to the frame's seed.
            let salt = self
                .id
                .bytes()
                .fold(0x243f_6a88_85a3_08d3, |h, b| splitmix64(h ^ u64::from(b)));

            let nozzle_at = |fraction: f32| {
                if keyed.is_empty() {
                    return mid;
                }
                let span = fraction * SPANS as f32;
                let at = (span as usize).min(SPANS - 1);
                keyed[at].lerp(keyed[at + 1], span - at as f32)
            };

            if stream {
                let start = elapsed * per_tick;
                // The ith marker crosses the plane when the cumulative budget
                // passes i + 1/2. Keep the fractional debt in its crossing time
                // too. When limited, distribute the available slots across the
                // entire frame, with no catch-up in the next one.
                let (debt, rate) = if count == n {
                    (start - start.round(), per_tick)
                } else {
                    (0., count as f64)
                };
                let end = f64::from(substep + 1) / f64::from(substeps);
                let boundary =
                    |step| (debt + rate * f64::from(step) / f64::from(substeps)).round() as usize;
                let first = if substep == 0 {
                    0
                } else {
                    boundary(substep).min(count)
                };
                let last = if substep + 1 == substeps {
                    count
                } else {
                    boundary(substep + 1).min(count)
                };
                let mut out = Vec::with_capacity((last - first).min(65536));

                let pitch = geometry.rest_volume.cbrt() / (PI64.sqrt() as f32 * radius);
                for i in first..last {
                    // Attach a disk sample to each crossing, never to the
                    // frame. No coherent rotation or axial phase reset.
                    let ordinal = (start.round() as u64).wrapping_add(i as u64);
                    let disk = ctx.inlet_disk(ordinal, salt, pitch);
                    let birth = (i as f64 + 0.5 - debt) / rate;
                    let n = nozzle_at((1. - birth) as f32);
                    let speed = along(&n);
                    // Keep the frozen field on the same physical clock
                    // when a frame is split or sampled late in a run.
                    let run = (f64::from(speed)
                        * f64::from(domain.frame_dt())
                        * (f64::from(frame) + birth)) as f32;
                    let (point, extra) = n.launch(disk, speed, run, salt);
                    // Only the residual flight from crossing to the end of
                    // this interval is missing from the grid integration.
                    let since = domain.frame_dt() * (end - birth).max(0.) as f32;
                    let exit =
                        geometry.limit_velocity(std::array::from_fn(|k| n.velocity[k] + extra[k]));
                    let dv = domain.gravity.map(|g| g * since);
                    let drift: [f32; 3] = std::array::from_fn(|k| exit[k] + 0.5 * dv[k]);
                    // Do not start a returning marker inside the nozzle.
                    let back = (drift[0] * n.axis[0] + drift[1] * n.axis[1] + drift[2] * n.axis[2])
                        .min(0.);
                    let p =
                        std::array::from_fn(|k| point[k] + (drift[k] - back * n.axis[k]) * since);
                    let velocity = std::array::from_fn(|k| exit[k] + dv[k]);
                    push_particle(&mut out, &geometry, ctx.mass, p, velocity);
                }
                return Ok(out);
            }

            let mut out = Vec::with_capacity(count.min(65536));
            let (u, v) = orthonormal_basis(axis);
            // Equal-area disk and a stratified swept interval. The source
            // origin is the upstream plane, one tick behind the visible lip;
            // with lip_inlet the session seeds after the step instead, and
            // the origin is the lip.
            // A Kronecker lattice admits a non-cubic number of markers.
            let rotation = ctx.unit(0, 1) * ctx.jitter;
            for i in 0..count {
                let q = (i as f64 + 0.5) / count as f64;
                let r = radius
                    * ((q + f64::from(ctx.unit(i, 0) - 0.5) * f64::from(ctx.jitter) / count as f64)
                        as f32)
                        .sqrt();
                let theta = TAU * ((i as f64 * 0.618033988749895).fract() as f32 + rotation);
                let fraction = ((i as f64 * 0.4142135623730951).fract() as f32
                    + ctx.unit(0, 2) * ctx.jitter)
                    .fract();
                let (sin, cos) = theta.sin_cos();
                if keyed.is_empty() {
                    let axial = length * fraction;
                    let p = std::array::from_fn(|k| {
                        origin[k] + axis[k] * axial + r * (cos * u[k] + sin * v[k])
                    });
                    push_particle(&mut out, &geometry, ctx.mass, p, self.initial_velocity);
                    continue;
                }
                let n = nozzle_at(fraction);
                let speed = along(&n);
                let since = domain.frame_dt() * fraction;
                let run = speed * domain.frame_dt() * (now as f32 - fraction);
                let (point, extra) =
                    n.launch([cos * r / radius, sin * r / radius], speed, run, salt);
                let p = std::array::from_fn(|k| point[k] + (n.axis[k] * speed + extra[k]) * since);
                let velocity = std::array::from_fn(|k| n.velocity[k] + extra[k]);
                push_particle(&mut out, &geometry, ctx.mass, p, velocity);
            }
            return Ok(out);
        }
        if !self.keyframes.is_empty() {
            return self
                .at(now)
                .emit_particles(domain, frame, seed, max_to_emit);
        }
        let mesh = match &self.shape {
            LiquidEmitterShape::MeshSurface {
                vertices,
                triangles,
            } => MeshCdf::new(vertices, triangles),
            _ => MeshCdf::empty(),
        };
        let solid = match &self.shape {
            LiquidEmitterShape::MeshSurface {
                vertices,
                triangles,
            } => MeshSolid::new(vertices, triangles),
            _ => None,
        };
        let desired = if let Some(solid) = &solid {
            solid.volume / f64::from(geometry.dx).powi(3)
                * f64::from(self.particles_per_cell)
        } else {
            self.shape.desired_count(
                f64::from(geometry.dx),
                f64::from(self.particles_per_cell),
                mesh.total_area,
            )
        };
        let target = clamp_count(desired).min(max_to_emit).min(geometry.capacity);
        if target == 0 {
            return Ok(Vec::new());
        }

        let ctx = SeedCtx {
            seed,
            jitter: self.jitter,
            mass: geometry.mass_for(self.particles_per_cell),
        };
        let mut out: Vec<GpuParticle> = Vec::with_capacity(target.min(1 << 16));

        match &self.shape {
            LiquidEmitterShape::Sphere { center, radius } => {
                let [n_radial, n_polar, n_azimuth] = strata3(target);
                for radial in 0..n_radial {
                    for polar in 0..n_polar {
                        for azimuth in 0..n_azimuth {
                            let index = (radial * n_polar + polar) * n_azimuth + azimuth;
                            let radius_fraction = ctx.frac(radial, n_radial, index, 0).cbrt();
                            let cos_theta = 1.0 - 2.0 * ctx.frac(polar, n_polar, index, 1);
                            let phi = TAU * ctx.frac(azimuth, n_azimuth, index, 2);
                            let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
                            let r = radius * radius_fraction;
                            let pos = [
                                center[0] + r * sin_theta * phi.cos(),
                                center[1] + r * sin_theta * phi.sin(),
                                center[2] + r * cos_theta,
                            ];
                            push_particle(
                                &mut out,
                                &geometry,
                                ctx.mass,
                                pos,
                                self.initial_velocity,
                            );
                        }
                    }
                }
            }
            LiquidEmitterShape::Box { min, max } => {
                let extents = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
                let [n_x, n_y, n_z] = strata3(target);
                if domain.liquid.uses_narrow_band() {
                    box_strata(
                        &mut out,
                        &geometry,
                        &ctx,
                        *min,
                        extents,
                        n_x * n_y * n_z,
                        self.initial_velocity,
                    );
                    return Ok(out);
                }
                for x in 0..n_x {
                    for y in 0..n_y {
                        for z in 0..n_z {
                            let index = (x * n_y + y) * n_z + z;
                            let u = ctx.frac(x, n_x, index, 0);
                            let v = ctx.frac(y, n_y, index, 1);
                            let w = ctx.frac(z, n_z, index, 2);
                            let pos = [
                                min[0] + extents[0] * u,
                                min[1] + extents[1] * v,
                                min[2] + extents[2] * w,
                            ];
                            push_particle(
                                &mut out,
                                &geometry,
                                ctx.mass,
                                pos,
                                self.initial_velocity,
                            );
                        }
                    }
                }
            }
            LiquidEmitterShape::Cylinder {
                center,
                radius,
                height,
            } => {
                let [n_radial, n_azimuth, n_axial] = strata3(target);
                for radial in 0..n_radial {
                    for azimuth in 0..n_azimuth {
                        for axial in 0..n_axial {
                            let index = (radial * n_azimuth + azimuth) * n_axial + axial;
                            let r = radius * ctx.frac(radial, n_radial, index, 0).sqrt();
                            let phi = TAU * ctx.frac(azimuth, n_azimuth, index, 1);
                            let y = center[1] + (ctx.frac(axial, n_axial, index, 2) - 0.5) * height;
                            let pos = [center[0] + r * phi.cos(), y, center[2] + r * phi.sin()];
                            push_particle(
                                &mut out,
                                &geometry,
                                ctx.mass,
                                pos,
                                self.initial_velocity,
                            );
                        }
                    }
                }
            }
            LiquidEmitterShape::Jet {
                origin,
                direction,
                radius,
            } => {
                let axis = normalize_or(*direction, [0.0, 0.0, 1.0]);
                let (basis_u, basis_v) = orthonormal_basis(axis);
                let length = JET_STUB_RADII * radius;
                let [n_radial, n_azimuth, n_axial] = strata3(target);
                for radial in 0..n_radial {
                    for azimuth in 0..n_azimuth {
                        for axial in 0..n_axial {
                            let index = (radial * n_azimuth + azimuth) * n_axial + axial;
                            let r = radius * ctx.frac(radial, n_radial, index, 0).sqrt();
                            let phi = TAU * ctx.frac(azimuth, n_azimuth, index, 1);
                            let travel = length * ctx.frac(axial, n_axial, index, 2);
                            let (sin_phi, cos_phi) = phi.sin_cos();
                            let radial_dir = [
                                basis_u[0] * cos_phi + basis_v[0] * sin_phi,
                                basis_u[1] * cos_phi + basis_v[1] * sin_phi,
                                basis_u[2] * cos_phi + basis_v[2] * sin_phi,
                            ];
                            let pos = [
                                origin[0] + axis[0] * travel + radial_dir[0] * r,
                                origin[1] + axis[1] * travel + radial_dir[1] * r,
                                origin[2] + axis[2] * travel + radial_dir[2] * r,
                            ];
                            push_particle(
                                &mut out,
                                &geometry,
                                ctx.mass,
                                pos,
                                self.initial_velocity,
                            );
                        }
                    }
                }
            }
            LiquidEmitterShape::CrownRing {
                center,
                major_radius,
                tube_radius,
                outward_speed,
                upward_speed,
            } => {
                let up = geometry.up;
                let (basis_u, basis_v) = orthonormal_basis(up);
                let [n_theta, n_phi, n_tube] = strata3(target);
                for theta in 0..n_theta {
                    for phi_index in 0..n_phi {
                        for tube in 0..n_tube {
                            let index = (theta * n_phi + phi_index) * n_tube + tube;
                            let angle = TAU * ctx.frac(theta, n_theta, index, 0);
                            let tube_angle = TAU * ctx.frac(phi_index, n_phi, index, 1);
                            let s = tube_radius * ctx.frac(tube, n_tube, index, 2).sqrt();
                            let (sin_angle, cos_angle) = angle.sin_cos();
                            let radial = [
                                basis_u[0] * cos_angle + basis_v[0] * sin_angle,
                                basis_u[1] * cos_angle + basis_v[1] * sin_angle,
                                basis_u[2] * cos_angle + basis_v[2] * sin_angle,
                            ];
                            let ring = major_radius + s * tube_angle.cos();
                            let lift = s * tube_angle.sin();
                            let pos = [
                                center[0] + radial[0] * ring + up[0] * lift,
                                center[1] + radial[1] * ring + up[1] * lift,
                                center[2] + radial[2] * ring + up[2] * lift,
                            ];
                            let vel = [
                                self.initial_velocity[0]
                                    + radial[0] * outward_speed
                                    + up[0] * upward_speed,
                                self.initial_velocity[1]
                                    + radial[1] * outward_speed
                                    + up[1] * upward_speed,
                                self.initial_velocity[2]
                                    + radial[2] * outward_speed
                                    + up[2] * upward_speed,
                            ];
                            push_particle(&mut out, &geometry, ctx.mass, pos, vel);
                        }
                    }
                }
            }
            LiquidEmitterShape::WallSplat {
                origin,
                target_normal,
                radius,
                speed,
                spread_angle_rad,
            } => {
                let normal = normalize_or(*target_normal, [0.0, 1.0, 0.0]);
                let (basis_u, basis_v) = orthonormal_basis(normal);
                let spread_cos = spread_angle_rad.cos();
                let spread_sin = spread_angle_rad.sin();
                let thickness = 0.5 * geometry.dx;
                let [n_radial, n_azimuth] = strata2(target);
                for radial in 0..n_radial {
                    for azimuth in 0..n_azimuth {
                        let index = radial * n_azimuth + azimuth;
                        let r = radius * ctx.frac(radial, n_radial, index, 0).sqrt();
                        let angle = TAU * ctx.frac(azimuth, n_azimuth, index, 1);
                        let (sin_angle, cos_angle) = angle.sin_cos();
                        let radial_dir = [
                            basis_u[0] * cos_angle + basis_v[0] * sin_angle,
                            basis_u[1] * cos_angle + basis_v[1] * sin_angle,
                            basis_u[2] * cos_angle + basis_v[2] * sin_angle,
                        ];
                        let offset = (ctx.unit(index, 2) - 0.5) * thickness;
                        let pos = [
                            origin[0] + radial_dir[0] * r + normal[0] * offset,
                            origin[1] + radial_dir[1] * r + normal[1] * offset,
                            origin[2] + radial_dir[2] * r + normal[2] * offset,
                        ];
                        let vel = [
                            self.initial_velocity[0]
                                + normal[0] * speed * spread_cos
                                + radial_dir[0] * speed * spread_sin,
                            self.initial_velocity[1]
                                + normal[1] * speed * spread_cos
                                + radial_dir[1] * speed * spread_sin,
                            self.initial_velocity[2]
                                + normal[2] * speed * spread_cos
                                + radial_dir[2] * speed * spread_sin,
                        ];
                        push_particle(&mut out, &geometry, ctx.mass, pos, vel);
                    }
                }
            }
            LiquidEmitterShape::MeshSurface {
                vertices,
                triangles,
            } => {
                if let Some(solid) = &solid {
                    for index in 0..target {
                        let pos = solid.sample(index, target, &ctx);
                        push_particle(
                            &mut out,
                            &geometry,
                            ctx.mass,
                            pos,
                            self.initial_velocity,
                        );
                    }
                    return Ok(out);
                }
                if mesh.entries.is_empty() || mesh.total_area <= 0.0 {
                    return Ok(out);
                }
                for index in 0..target {
                    let area_fraction = ((index as f64)
                        + 0.5
                        + (f64::from(ctx.unit(index, 0)) - 0.5) * f64::from(self.jitter))
                        / target as f64;
                    let slot = mesh
                        .entries
                        .partition_point(|&(_, cumulative)| {
                            cumulative < area_fraction * mesh.total_area
                        })
                        .min(mesh.entries.len() - 1);
                    let Some(&(triangle_index, _)) = mesh.entries.get(slot) else {
                        continue;
                    };
                    let Some(triangle) = triangles.get(triangle_index) else {
                        continue;
                    };
                    let mut corners = [[0.0f32; 3]; 3];
                    let mut resolved = true;
                    for (corner, &vertex_index) in triangle.iter().enumerate() {
                        match vertices.get(vertex_index as usize) {
                            Some(vertex) => corners[corner] = *vertex,
                            None => resolved = false,
                        }
                    }
                    if !resolved {
                        continue;
                    }
                    let mut u = r2_fraction(index, 0.754_877_666_246_692_7);
                    let mut v = r2_fraction(index, 0.569_840_290_998_053_2);
                    u = (u + (ctx.unit(index, 1) - 0.5) * self.jitter).clamp(0.0, 1.0);
                    v = (v + (ctx.unit(index, 2) - 0.5) * self.jitter).clamp(0.0, 1.0);
                    if u + v > 1.0 {
                        u = 1.0 - u;
                        v = 1.0 - v;
                    }
                    let edge1 = sub(corners[1], corners[0]);
                    let edge2 = sub(corners[2], corners[0]);
                    let mut pos = [
                        corners[0][0] + edge1[0] * u + edge2[0] * v,
                        corners[0][1] + edge1[1] * u + edge2[1] * v,
                        corners[0][2] + edge1[2] * u + edge2[2] * v,
                    ];
                    let normal = cross(edge1, edge2);
                    let normal_len = vec_norm(normal);
                    if normal_len > 1.0e-12 {
                        let shift = (ctx.unit(index, 3) - 0.5) * geometry.dx;
                        pos[0] += normal[0] / normal_len * shift;
                        pos[1] += normal[1] / normal_len * shift;
                        pos[2] += normal[2] / normal_len * shift;
                    }
                    push_particle(&mut out, &geometry, ctx.mass, pos, self.initial_velocity);
                }
            }
        }
        out.truncate(target);
        Ok(out)
    }

    /// Re-express this emitter in a domain-local frame: `p_local =
    /// R^T (p_world - origin)`.
    ///
    /// Point and direction shapes transform directly. Rotated `Box` and
    /// `Cylinder` emitters become closed `MeshSurface` shapes, which emit
    /// uniformly inside their solid volume, so particles stay strictly inside
    /// the exact rotated world shape instead of its inflated local AABB.
    pub fn transformed_to_local(&self, xf: &DomainTransform) -> Self {
        if xf.is_identity() {
            return self.clone();
        }
        let mut out = self.clone();
        out.initial_velocity = xf.dir_world_to_local(self.initial_velocity);
        out.keyframes = self
            .keyframes
            .iter()
            .map(|k| EmitterKeyframe {
                frame: k.frame,
                origin: k.origin.map(|o| xf.point_world_to_local(o)),
                direction: k.direction.map(|d| transform_direction(xf, d)),
                radius: k.radius,
                speed: k.speed,
                initial_velocity: k
                    .initial_velocity
                    .map(|v| xf.dir_world_to_local(v)),
                spread: k.spread,
                turbulence: k.turbulence,
                turbulence_scale: k.turbulence_scale,
            })
            .collect();
        out.shape = match &self.shape {
            LiquidEmitterShape::Sphere { center, radius } => LiquidEmitterShape::Sphere {
                center: xf.point_world_to_local(*center),
                radius: *radius,
            },
            LiquidEmitterShape::Box { min, max } => {
                let pure_translation = xf.rotation == [0.0, 0.0, 0.0, 1.0]
                    || xf.rotation == [0.0, 0.0, 0.0, -1.0];
                if pure_translation {
                    LiquidEmitterShape::Box {
                        min: xf.point_world_to_local(*min),
                        max: xf.point_world_to_local(*max),
                    }
                } else {
                    transformed_box_mesh(xf, *min, *max)
                }
            }
            LiquidEmitterShape::Cylinder {
                center,
                radius,
                height,
            } => {
                let center_local = xf.point_world_to_local(*center);
                let axis_local = xf.dir_world_to_local([0.0, 1.0, 0.0]);
                let axis_aligned = axis_local[0].abs() < 1.0e-7
                    && axis_local[2].abs() < 1.0e-7
                    && axis_local[1] > 0.0;
                if axis_aligned {
                    LiquidEmitterShape::Cylinder {
                        center: center_local,
                        radius: *radius,
                        height: *height,
                    }
                } else {
                    rotated_cylinder_mesh(center_local, axis_local, *radius, *height)
                }
            }
            LiquidEmitterShape::Jet {
                origin,
                direction,
                radius,
            } => LiquidEmitterShape::Jet {
                origin: xf.point_world_to_local(*origin),
                direction: transform_direction(xf, *direction),
                radius: *radius,
            },
            LiquidEmitterShape::CrownRing {
                center,
                major_radius,
                tube_radius,
                outward_speed,
                upward_speed,
            } => LiquidEmitterShape::CrownRing {
                center: xf.point_world_to_local(*center),
                major_radius: *major_radius,
                tube_radius: *tube_radius,
                outward_speed: *outward_speed,
                upward_speed: *upward_speed,
            },
            LiquidEmitterShape::WallSplat {
                origin,
                target_normal,
                radius,
                speed,
                spread_angle_rad,
            } => LiquidEmitterShape::WallSplat {
                origin: xf.point_world_to_local(*origin),
                target_normal: transform_direction(xf, *target_normal),
                radius: *radius,
                speed: *speed,
                spread_angle_rad: *spread_angle_rad,
            },
            LiquidEmitterShape::MeshSurface {
                vertices,
                triangles,
            } => LiquidEmitterShape::MeshSurface {
                vertices: vertices
                    .iter()
                    .map(|v| xf.point_world_to_local(*v))
                    .collect(),
                triangles: triangles.clone(),
            },
        };
        out
    }
}
// ---------------------------------------------------------------------------------------------
// Gas / smoke / fire voxel emitters
// ---------------------------------------------------------------------------------------------

/// EmberGen-class voxel emitter volume; shape codes match `gas_advect.wgsl`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum GasEmitterShape {
    /// Solid ball, code `0`.
    Sphere {
        /// World-space center (m).
        center: [f32; 3],
        /// Ball radius (m), `> 0`.
        radius: f32,
    },
    /// Axis-aligned box, code `1`.
    Box {
        /// World-space center (m).
        center: [f32; 3],
        /// Half extents along each axis (m), all `> 0`.
        half_extents: [f32; 3],
    },
    /// Solid cylinder with its axis along world +Y, code `2`.
    Cylinder {
        /// World-space centroid (m).
        center: [f32; 3],
        /// Cross-section radius (m), `> 0`.
        radius: f32,
        /// Half height along +Y (m), `> 0`.
        half_height: f32,
    },
    /// Widening column jet, code `3`.
    Jet {
        /// Nozzle mouth center (m).
        origin: [f32; 3],
        /// Non-zero plume axis; normalized internally.
        direction: [f32; 3],
        /// Nozzle radius (m), `> 0`.
        radius: f32,
    },
}

impl GasEmitterShape {
    /// Validate extents, finiteness, and axis directions.
    pub fn validate(&self) -> FluidResult<()> {
        match self {
            Self::Sphere { center, radius } => {
                check_coord("gas sphere.center", *center)?;
                check_range("gas sphere.radius", *radius, MIN_EXTENT_M, MAX_EXTENT_M)?;
            }
            Self::Box {
                center,
                half_extents,
            } => {
                check_coord("gas box.center", *center)?;
                for (axis, extent) in half_extents.iter().enumerate() {
                    check_range(
                        &format!("gas box.half_extents[{axis}]"),
                        *extent,
                        MIN_EXTENT_M,
                        MAX_EXTENT_M,
                    )?;
                }
            }
            Self::Cylinder {
                center,
                radius,
                half_height,
            } => {
                check_coord("gas cylinder.center", *center)?;
                check_range("gas cylinder.radius", *radius, MIN_EXTENT_M, MAX_EXTENT_M)?;
                check_range(
                    "gas cylinder.half_height",
                    *half_height,
                    MIN_EXTENT_M,
                    MAX_EXTENT_M,
                )?;
            }
            Self::Jet {
                origin,
                direction,
                radius,
            } => {
                check_coord("gas jet.origin", *origin)?;
                check_direction("gas jet.direction", *direction)?;
                check_range("gas jet.radius", *radius, MIN_EXTENT_M, MAX_EXTENT_M)?;
            }
        }
        Ok(())
    }

    /// Shape discriminant consumed by `gas_advect.wgsl`.
    const fn gpu_code(&self) -> u32 {
        match self {
            Self::Sphere { .. } => 0,
            Self::Box { .. } => 1,
            Self::Cylinder { .. } => 2,
            Self::Jet { .. } => 3,
        }
    }
}

/// A continuous volumetric gas/smoke/fire emitter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GasEmitter {
    /// Stable, non-empty identifier.
    pub id: String,
    /// Injection volume.
    pub shape: GasEmitterShape,
    /// Injected smoke/soot density per unit of emission rate, `>= 0`.
    pub density: f32,
    /// Injected temperature in Kelvin (clamped to `1..=8000` by the gas shader).
    pub temperature_k: f32,
    /// Injected fuel mass fraction, `>= 0`.
    pub fuel: f32,
    /// Injected upward jet velocity along `-gravity` (m/s), `>= 0`.
    pub speed: f32,
    /// Emission strength multiplier per second, `>= 0`.
    pub emission_rate: f32,
    /// First frame (inclusive) that injects.
    pub start_frame: u32,
    /// Last frame (inclusive) that injects; `None` means unbounded.
    pub end_frame: Option<u32>,
    /// Master switch; a disabled emitter is packed with `active = 0`.
    pub enabled: bool,
}

impl GasEmitter {
    /// Validate the identifier, shape, scalar fields, and frame window.
    pub fn validate(&self) -> FluidResult<()> {
        check_emitter_id("gas emitter", &self.id)?;
        self.shape.validate()?;
        check_range("gas emitter density", self.density, 0.0, 1.0e5)?;
        check_range(
            "gas emitter temperature_k",
            self.temperature_k,
            1.0,
            MAX_TEMPERATURE_K,
        )?;
        check_range("gas emitter fuel", self.fuel, 0.0, 1.0e5)?;
        check_range("gas emitter speed", self.speed, 0.0, MAX_SPEED_MPS)?;
        check_range("gas emitter emission_rate", self.emission_rate, 0.0, 1.0e6)?;
        if let Some(end) = self.end_frame
            && end < self.start_frame
        {
            return Err(FluidError::InvalidConfig(format!(
                "end_frame = {end} must be >= start_frame = {}",
                self.start_frame
            )));
        }
        Ok(())
    }

    /// Whether this emitter injects on `frame`.
    pub fn is_active(&self, frame: u32) -> bool {
        self.enabled && frame_in_window(self.start_frame, self.end_frame, frame)
    }

    /// Re-express this gas emitter in a domain-local frame.
    ///
    /// Spheres, jets and cylinder anchors transform their centre/origin and
    /// direction; a rotated box becomes the local AABB of its rotated corners
    /// (the GPU gas emitter packs axis-aligned extents).
    pub fn transformed_to_local(&self, xf: &DomainTransform) -> Self {
        if xf.is_identity() {
            return self.clone();
        }
        let mut out = self.clone();
        out.shape = match &self.shape {
            GasEmitterShape::Sphere { center, radius } => GasEmitterShape::Sphere {
                center: xf.point_world_to_local(*center),
                radius: *radius,
            },
            GasEmitterShape::Box {
                center,
                half_extents,
            } => {
                let local_axes = [
                    xf.dir_world_to_local([1.0, 0.0, 0.0]),
                    xf.dir_world_to_local([0.0, 1.0, 0.0]),
                    xf.dir_world_to_local([0.0, 0.0, 1.0]),
                ];
                let local_half = std::array::from_fn(|axis| {
                    local_axes[0][axis].abs() * half_extents[0]
                        + local_axes[1][axis].abs() * half_extents[1]
                        + local_axes[2][axis].abs() * half_extents[2]
                });
                GasEmitterShape::Box {
                    center: xf.point_world_to_local(*center),
                    half_extents: local_half,
                }
            }
            GasEmitterShape::Cylinder {
                center,
                radius,
                half_height,
            } => GasEmitterShape::Cylinder {
                center: xf.point_world_to_local(*center),
                radius: *radius,
                half_height: *half_height,
            },
            GasEmitterShape::Jet {
                origin,
                direction,
                radius,
            } => GasEmitterShape::Jet {
                origin: xf.point_world_to_local(*origin),
                direction: transform_direction(xf, *direction),
                radius: *radius,
            },
        };
        out
    }

    /// Pack into the 64-byte `GpuGasEmitter` read by `gas_advect.wgsl`.
    ///
    /// `pos_radius.xyz` is the shape anchor (center, box center, cylinder centroid, or jet origin),
    /// `pos_radius.w` the sphere/cylinder/jet radius (bounding-sphere radius for boxes),
    /// `extents_rate.xyz` the box half extents, cylinder radial/axial half extents, or the unit jet
    /// axis scaled by a four-radius plume extent, and `extents_rate.w` the emission rate.
    /// Non-finite inputs are sanitized so the packed struct is always finite.
    pub fn to_gpu(&self, frame: u32, seed: u32) -> GpuGasEmitter {
        let (anchor, radius, extents) = match &self.shape {
            GasEmitterShape::Sphere { center, radius } => {
                (*center, *radius, [*radius, *radius, *radius])
            }
            GasEmitterShape::Box {
                center,
                half_extents,
            } => (*center, vec_norm(*half_extents), *half_extents),
            GasEmitterShape::Cylinder {
                center,
                radius,
                half_height,
            } => (*center, *radius, [*radius, *half_height, *radius]),
            GasEmitterShape::Jet {
                origin,
                direction,
                radius,
            } => {
                let axis = normalize_or(*direction, [0.0, 1.0, 0.0]);
                let safe_radius = finite_or(*radius, MIN_EXTENT_M).max(MIN_EXTENT_M);
                let plume = GAS_JET_PLUME_RADII * safe_radius;
                (
                    *origin,
                    *radius,
                    [axis[0] * plume, axis[1] * plume, axis[2] * plume],
                )
            }
        };

        GpuGasEmitter {
            shape_flags: [
                self.shape.gpu_code(),
                u32::from(self.is_active(frame)),
                seed,
                0,
            ],
            pos_radius: [
                finite_or(anchor[0], 0.0),
                finite_or(anchor[1], 0.0),
                finite_or(anchor[2], 0.0),
                finite_or(radius, MIN_EXTENT_M).clamp(MIN_EXTENT_M, MAX_EXTENT_M),
            ],
            extents_rate: [
                finite_or(extents[0], 0.0),
                finite_or(extents[1], 0.0),
                finite_or(extents[2], 0.0),
                finite_or(self.emission_rate, 0.0).clamp(0.0, 1.0e6),
            ],
            fields: [
                finite_or(self.density, 0.0).clamp(0.0, 1.0e5),
                finite_or(self.temperature_k, 1.0).clamp(1.0, MAX_TEMPERATURE_K),
                finite_or(self.fuel, 0.0).clamp(0.0, 1.0e5),
                finite_or(self.speed, 0.0).clamp(0.0, MAX_SPEED_MPS),
            ],
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Validation helpers
// ---------------------------------------------------------------------------------------------

fn check_emitter_id(kind: &str, id: &str) -> FluidResult<()> {
    if id.trim().is_empty() {
        return Err(FluidError::InvalidConfig(format!(
            "{kind}.id must not be empty"
        )));
    }
    if id.len() > 256 {
        return Err(FluidError::InvalidConfig(format!(
            "{kind}.id must be at most 256 bytes (got {})",
            id.len()
        )));
    }
    Ok(())
}

fn check_finite(name: &str, value: f32) -> FluidResult<()> {
    if !value.is_finite() {
        return Err(FluidError::InvalidConfig(format!(
            "{name} must be finite (got {value})"
        )));
    }
    Ok(())
}

fn check_range(name: &str, value: f32, low: f32, high: f32) -> FluidResult<()> {
    if !value.is_finite() || value < low || value > high {
        return Err(FluidError::InvalidConfig(format!(
            "{name} = {value} must be finite and within [{low}, {high}]"
        )));
    }
    Ok(())
}

fn check_coord(name: &str, value: [f32; 3]) -> FluidResult<()> {
    for (axis, component) in value.iter().enumerate() {
        if !component.is_finite() || component.abs() > MAX_COORD_M {
            return Err(FluidError::InvalidConfig(format!(
                "{name}[{axis}] = {component} must be finite and within +/-{MAX_COORD_M} m"
            )));
        }
    }
    check_finite(name, vec_norm(value))
}

fn check_direction(name: &str, value: [f32; 3]) -> FluidResult<()> {
    check_coord(name, value)?;
    let length = vec_norm(value);
    if !(MIN_EXTENT_M..=MAX_SPEED_MPS).contains(&length) {
        return Err(FluidError::InvalidConfig(format!(
            "{name} = {value:?} must be a non-degenerate direction (length {length})"
        )));
    }
    Ok(())
}

fn finite_or(value: f32, fallback: f32) -> f32 {
    if value.is_finite() { value } else { fallback }
}

/// Narrow a positive `f64` quantity into a strictly positive, finite `f32`.
fn positive_f32(value: f64) -> f32 {
    if value.is_finite() && value >= f64::from(f32::MIN_POSITIVE) {
        value.min(f64::from(f32::MAX)) as f32
    } else {
        f32::MIN_POSITIVE
    }
}

fn frame_in_window(start: u32, end: Option<u32>, frame: u32) -> bool {
    frame >= start && end.is_none_or(|last| frame <= last)
}

fn clamp_count(desired: f64) -> usize {
    if !desired.is_finite() || desired <= 0.0 {
        return 0;
    }
    let rounded = desired.round().max(1.0);
    if rounded >= usize::MAX as f64 {
        usize::MAX
    } else {
        rounded as usize
    }
}

// ---------------------------------------------------------------------------------------------
// Stratification
// ---------------------------------------------------------------------------------------------

/// Balanced 3-axis stratum counts whose product never exceeds `target`.
fn strata3(target: usize) -> [usize; 3] {
    if target == 0 {
        return [1, 1, 1];
    }
    let mut counts = [1usize; 3];
    let mut product = 1usize;
    loop {
        let mut chosen: Option<usize> = None;
        for axis in 0..3 {
            let candidate = product / counts[axis] * (counts[axis] + 1);
            if candidate <= target
                && chosen.is_none_or(|current: usize| counts[axis] < counts[current])
            {
                chosen = Some(axis);
            }
        }
        match chosen {
            Some(axis) => {
                product = product / counts[axis] * (counts[axis] + 1);
                counts[axis] += 1;
            }
            None => return counts,
        }
    }
}

/// Balanced 2-axis (radial, azimuthal) stratum counts whose product never exceeds `target`.
fn strata2(target: usize) -> [usize; 2] {
    let target = target.max(1);
    let mut radial = 1usize;
    while (radial + 1).saturating_mul(radial + 1) <= target {
        radial += 1;
    }
    let azimuth = (target / radial).max(1);
    [radial, azimuth]
}

/// Stratum-local fraction in `[0, 1]`; `jitter = 0` yields the stratum center.
#[derive(Debug, Clone, Copy)]
struct SeedCtx {
    seed: u64,
    jitter: f32,
    mass: f32,
}

impl SeedCtx {
    fn unit(&self, index: usize, channel: usize) -> f32 {
        jitter_unit(self.seed, index, channel)
    }

    /// R2 samples of the mouth in emission order. Fixed-point increments
    /// (1/plastic constant and its square, in turns) retain the low bits
    /// of the ordinal even on long runs. Jitter each site independently
    /// by at most half a marker pitch, reflecting at the square boundary.
    fn inlet_disk(&self, ordinal: u64, salt: u64, pitch: f32) -> [f32; 2] {
        let sample = |step: u64, channel| {
            let phase = ordinal
                .wrapping_mul(step)
                .wrapping_add(splitmix64(salt ^ step));
            let jitter = jitter_unit(self.seed ^ splitmix64(ordinal), 0, channel) - 0.5;
            let x = unit_from_bits(phase) + self.jitter * jitter * pitch.min(1.);
            1. - 2. * (x.abs() - 1.).abs()
        };
        let x = sample(0xc13f_a9a9_02a6_328f, 0);
        let y = sample(0x91e1_0da5_c79e_7b1d, 1);
        // Concentric equal-area square-to-disk map. Unlike polar (sqrt,
        // angle) this preserves neighbour spacing near the centre too.
        let (radius, octant) = if x.abs() > y.abs() {
            (x, y / x)
        } else if y != 0. {
            (y, 2. - x / y)
        } else {
            return [0.; 2];
        };
        let (s, c) = (std::f32::consts::FRAC_PI_4 * octant).sin_cos();
        [radius * c, radius * s]
    }

    fn frac(&self, stratum: usize, count: usize, index: usize, channel: usize) -> f32 {
        let count = count.max(1) as f32;
        let jittered = 0.5 + (self.unit(index, channel) - 0.5) * self.jitter;
        ((stratum as f32) + jittered) / count
    }
}

/// Stateless mixing hash (SplitMix64 finalizer with the golden-ratio increment).
fn splitmix64(mut state: u64) -> u64 {
    state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    state = (state ^ (state >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    state = (state ^ (state >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    state ^ (state >> 31)
}

fn unit_from_bits(bits: u64) -> f32 {
    ((bits >> 40) as f32) * (1.0 / 16_777_216.0)
}

fn jitter_unit(seed: u64, index: usize, channel: usize) -> f32 {
    let salt = match channel {
        0 => JITTER_CHANNEL_A,
        1 => JITTER_CHANNEL_B,
        2 => JITTER_CHANNEL_C,
        _ => JITTER_CHANNEL_D,
    };
    let key = seed
        ^ (index as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)
        ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    unit_from_bits(splitmix64(key))
}

/// R2 low-discrepancy fraction used for mesh barycentric coordinates.
fn r2_fraction(index: usize, alpha: f64) -> f32 {
    (0.5 + (index as f64) * alpha).fract() as f32
}

// ---------------------------------------------------------------------------------------------
// Small vector helpers
// ---------------------------------------------------------------------------------------------

fn vec_norm(value: [f32; 3]) -> f32 {
    (value[0] * value[0] + value[1] * value[1] + value[2] * value[2]).sqrt()
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize_or(value: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let length = vec_norm(value);
    if length.is_finite() && length > 1.0e-6 {
        [value[0] / length, value[1] / length, value[2] / length]
    } else {
        fallback
    }
}

/// Two unit vectors spanning the plane perpendicular to `normal`.
fn orthonormal_basis(normal: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let reference = if normal[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let first = normalize_or(cross(normal, reference), [0.0, 1.0, 0.0]);
    let second = normalize_or(cross(normal, first), [0.0, 0.0, 1.0]);
    (first, second)
}

fn transform_direction(xf: &DomainTransform, direction: [f32; 3]) -> [f32; 3] {
    let local = xf.dir_world_to_local(direction);
    normalize_or(local, normalize_or(direction, [0.0, 0.0, 1.0]))
}

/// Closed, outward-oriented mesh of the exactly rotated local box corners.
fn transformed_box_mesh(
    xf: &DomainTransform,
    min: [f32; 3],
    max: [f32; 3],
) -> LiquidEmitterShape {
    let corner = |x: f32, y: f32, z: f32| xf.point_world_to_local([x, y, z]);
    let vertices = vec![
        corner(min[0], min[1], min[2]),
        corner(max[0], min[1], min[2]),
        corner(max[0], max[1], min[2]),
        corner(min[0], max[1], min[2]),
        corner(min[0], min[1], max[2]),
        corner(max[0], min[1], max[2]),
        corner(max[0], max[1], max[2]),
        corner(min[0], max[1], max[2]),
    ];
    let triangles = vec![
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [3, 7, 6],
        [3, 6, 2],
        [0, 4, 7],
        [0, 7, 3],
        [1, 6, 5],
        [1, 2, 6],
    ];
    LiquidEmitterShape::MeshSurface {
        vertices,
        triangles,
    }
}

/// Closed mesh of a cylinder whose exact axis has been rotated into local space.
fn rotated_cylinder_mesh(
    center: [f32; 3],
    axis: [f32; 3],
    radius: f32,
    height: f32,
) -> LiquidEmitterShape {
    const SIDES: usize = 64;
    let axis = normalize_or(axis, [0.0, 1.0, 0.0]);
    let (u, v) = orthonormal_basis(axis);
    let half_height = 0.5 * height;
    let centroid = center;
    let mut vertices = Vec::with_capacity(SIDES * 2);
    for i in 0..SIDES {
        let angle = TAU * i as f32 / SIDES as f32;
        let (sin, cos) = angle.sin_cos();
        vertices.push([
            center[0] + axis[0] * -half_height + radius * (u[0] * cos + v[0] * sin),
            center[1] + axis[1] * -half_height + radius * (u[1] * cos + v[1] * sin),
            center[2] + axis[2] * -half_height + radius * (u[2] * cos + v[2] * sin),
        ]);
    }
    for i in 0..SIDES {
        let angle = TAU * i as f32 / SIDES as f32;
        let (sin, cos) = angle.sin_cos();
        vertices.push([
            center[0] + axis[0] * half_height + radius * (u[0] * cos + v[0] * sin),
            center[1] + axis[1] * half_height + radius * (u[1] * cos + v[1] * sin),
            center[2] + axis[2] * half_height + radius * (u[2] * cos + v[2] * sin),
        ]);
    }
    let mut triangles = Vec::with_capacity(SIDES * 4);
    let push_oriented = |tri: [u32; 3], triangles: &mut Vec<[u32; 3]>| {
        let a = vertices[tri[0] as usize];
        let b = vertices[tri[1] as usize];
        let c = vertices[tri[2] as usize];
        let to_centroid = [
            a[0] - centroid[0],
            a[1] - centroid[1],
            a[2] - centroid[2],
        ];
        let rel_b = [
            b[0] - centroid[0],
            b[1] - centroid[1],
            b[2] - centroid[2],
        ];
        let rel_c = [
            c[0] - centroid[0],
            c[1] - centroid[1],
            c[2] - centroid[2],
        ];
        let cross_bc = cross(rel_b, rel_c);
        let vol6 = to_centroid[0] * cross_bc[0]
            + to_centroid[1] * cross_bc[1]
            + to_centroid[2] * cross_bc[2];
        if vol6 < 0.0 {
            triangles.push([tri[0], tri[2], tri[1]]);
        } else {
            triangles.push(tri);
        }
    };
    for i in 0..SIDES {
        let j = (i + 1) % SIDES;
        let bi = i as u32;
        let bj = j as u32;
        let ti = (SIDES + i) as u32;
        let tj = (SIDES + j) as u32;
        push_oriented([bi, bj, tj], &mut triangles);
        push_oriented([bi, tj, ti], &mut triangles);
    }
    let top0 = SIDES as u32;
    let bot0 = 0u32;
    for i in 1..(SIDES as u32 - 1) {
        push_oriented([top0, top0 + i, top0 + i + 1], &mut triangles);
        push_oriented([bot0, bot0 + i + 1, bot0 + i], &mut triangles);
    }
    LiquidEmitterShape::MeshSurface {
        vertices,
        triangles,
    }
}

/// World up axis for the domain (`-gravity` normalized, `+Y` when gravity is zero).
fn up_direction(domain: &DomainConfig) -> [f32; 3] {
    let gravity = domain.gravity;
    if gravity.iter().all(|component| component.is_finite()) {
        let length = vec_norm(gravity);
        if length > 1.0e-6 {
            return [
                -gravity[0] / length,
                -gravity[1] / length,
                -gravity[2] / length,
            ];
        }
    }
    [0.0, 1.0, 0.0]
}

// ---------------------------------------------------------------------------------------------
// Mesh sampling support
// ---------------------------------------------------------------------------------------------

/// Cumulative area distribution over the non-degenerate triangles of a mesh emitter.
struct MeshCdf {
    entries: Vec<(usize, f64)>,
    total_area: f64,
}

impl MeshCdf {
    fn empty() -> Self {
        Self {
            entries: Vec::new(),
            total_area: 0.0,
        }
    }

    fn new(vertices: &[[f32; 3]], triangles: &[[u32; 3]]) -> Self {
        let mut entries = Vec::with_capacity(triangles.len());
        let mut total_area = 0.0f64;
        for (triangle_index, triangle) in triangles.iter().enumerate() {
            if let Some(area) = triangle_area(vertices, *triangle)
                && area > MIN_TRIANGLE_AREA_M2
            {
                total_area += area;
                entries.push((triangle_index, total_area));
            }
        }
        Self {
            entries,
            total_area,
        }
    }
}

/// One tetrahedron of a closed star-shaped mesh's solid decomposition.
struct SolidTet {
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
    cumulative: f64,
}

/// Closed, consistently oriented triangle mesh decomposed into volume tets
/// around its vertex centroid. Sampling is uniform by volume and strictly
/// inside the mesh.
struct MeshSolid {
    centroid: [f32; 3],
    tets: Vec<SolidTet>,
    volume: f64,
}

impl MeshSolid {
    fn new(vertices: &[[f32; 3]], triangles: &[[u32; 3]]) -> Option<Self> {
        if vertices.len() < 4 || triangles.len() < 4 {
            return None;
        }
        let mut edges: HashMap<(u32, u32), i32> = HashMap::with_capacity(triangles.len() * 3);
        let mut used = vec![false; vertices.len()];
        for triangle in triangles {
            for &index in triangle {
                if index as usize >= vertices.len() {
                    return None;
                }
                used[index as usize] = true;
            }
            let [a, b, c] = *triangle;
            for (u, v) in [(a, b), (b, c), (c, a)] {
                if u == v {
                    return None;
                }
                *edges.entry((u, v)).or_default() += 1;
                *edges.entry((v, u)).or_default() -= 1;
            }
        }
        if edges.values().any(|&balance| balance != 0) {
            return None;
        }
        let mut sum = [0.0f64; 3];
        let mut count = 0usize;
        for (i, vertex) in vertices.iter().enumerate() {
            if !used[i] {
                continue;
            }
            for axis in 0..3 {
                sum[axis] += f64::from(vertex[axis]);
            }
            count += 1;
        }
        if count == 0 {
            return None;
        }
        let centroid = [
            (sum[0] / count as f64) as f32,
            (sum[1] / count as f64) as f32,
            (sum[2] / count as f64) as f32,
        ];
        let g = centroid;
        let mut tets = Vec::with_capacity(triangles.len());
        let mut cumulative = 0.0f64;
        let mut sign = 0.0f64;
        for triangle in triangles {
            let a = *vertices.get(triangle[0] as usize)?;
            let b = *vertices.get(triangle[1] as usize)?;
            let c = *vertices.get(triangle[2] as usize)?;
            let rel = |p: [f32; 3]| {
                [
                    f64::from(p[0] - g[0]),
                    f64::from(p[1] - g[1]),
                    f64::from(p[2] - g[2]),
                ]
            };
            let (ra, rb, rc) = (rel(a), rel(b), rel(c));
            let cross = [
                rb[1] * rc[2] - rb[2] * rc[1],
                rb[2] * rc[0] - rb[0] * rc[2],
                rb[0] * rc[1] - rb[1] * rc[0],
            ];
            let v6 = ra[0] * cross[0] + ra[1] * cross[1] + ra[2] * cross[2];
            if !v6.is_finite() || v6.abs() <= 1.0e-12 {
                continue;
            }
            if sign == 0.0 {
                sign = v6.signum();
            } else if v6.signum() != sign {
                return None;
            }
            cumulative += v6.abs();
            tets.push(SolidTet {
                a,
                b,
                c,
                cumulative,
            });
        }
        if tets.is_empty() || cumulative <= 0.0 {
            return None;
        }
        Some(Self {
            centroid,
            tets,
            volume: cumulative / 6.0,
        })
    }

    fn sample(&self, index: usize, target: usize, ctx: &SeedCtx) -> [f32; 3] {
        let fraction = (((index as f64)
            + 0.5
            + (f64::from(ctx.unit(index, 0)) - 0.5) * f64::from(ctx.jitter))
            / target as f64)
            .clamp(0.0, 1.0 - f64::EPSILON);
        let threshold = fraction * self.tets.last().map_or(0.0, |t| t.cumulative);
        let slot = self
            .tets
            .partition_point(|tet| tet.cumulative < threshold)
            .min(self.tets.len() - 1);
        let tet = &self.tets[slot];
        let mut r = [ctx.unit(index, 1), ctx.unit(index, 2), ctx.unit(index, 3)];
        r.sort_by(|a, b| a.total_cmp(b));
        let d0 = f64::from(r[0]);
        let d1 = f64::from(r[1] - r[0]);
        let d2 = f64::from(r[2] - r[1]);
        let d3 = f64::from(1.0 - r[2]);
        [
            (d0 * f64::from(tet.a[0])
                + d1 * f64::from(tet.b[0])
                + d2 * f64::from(tet.c[0])
                + d3 * f64::from(self.centroid[0])) as f32,
            (d0 * f64::from(tet.a[1])
                + d1 * f64::from(tet.b[1])
                + d2 * f64::from(tet.c[1])
                + d3 * f64::from(self.centroid[1])) as f32,
            (d0 * f64::from(tet.a[2])
                + d1 * f64::from(tet.b[2])
                + d2 * f64::from(tet.c[2])
                + d3 * f64::from(self.centroid[2])) as f32,
        ]
    }
}

fn triangle_area(vertices: &[[f32; 3]], triangle: [u32; 3]) -> Option<f64> {
    let a = *vertices.get(triangle[0] as usize)?;
    let b = *vertices.get(triangle[1] as usize)?;
    let c = *vertices.get(triangle[2] as usize)?;
    let ab = [
        f64::from(b[0]) - f64::from(a[0]),
        f64::from(b[1]) - f64::from(a[1]),
        f64::from(b[2]) - f64::from(a[2]),
    ];
    let ac = [
        f64::from(c[0]) - f64::from(a[0]),
        f64::from(c[1]) - f64::from(a[1]),
        f64::from(c[2]) - f64::from(a[2]),
    ];
    let normal = [
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ];
    let area = 0.5 * (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
    if area.is_finite() { Some(area) } else { None }
}

// ---------------------------------------------------------------------------------------------
// Domain view and particle construction
// ---------------------------------------------------------------------------------------------

/// Validated geometric and tuning view of a [`DomainConfig`] used while seeding.
struct DomainGeometry {
    min: [f32; 3],
    max: [f32; 3],
    dx: f32,
    half_cell: f32,
    up: [f32; 3],
    rest_density: f32,
    /// Rest volume of one seeded particle in m^3 (`dx^3 / particles_per_cell`).
    rest_volume: f32,
    max_speed: f32,
    capacity: usize,
}

impl DomainGeometry {
    /// Validate `domain` for seeding and derive the true rest volume of one
    /// particle when `particles_per_cell` particles share a voxel.
    fn new(domain: &DomainConfig, particles_per_cell: u32) -> FluidResult<Self> {
        if matches!(domain.mode, SolverMode::Gas) {
            return Err(FluidError::InvalidConfig(
                "liquid emitters require SolverMode::Liquid or SolverMode::Coupled".into(),
            ));
        }
        if domain.resolution.contains(&0) {
            return Err(FluidError::InvalidConfig(
                "domain.resolution axes must be non-zero".into(),
            ));
        }
        for axis in 0..3 {
            let low = domain.domain_min[axis];
            let high = domain.domain_max[axis];
            if !low.is_finite() || !high.is_finite() || high <= low {
                return Err(FluidError::InvalidConfig(format!(
                    "domain bounds along axis {axis} must be finite with max > min (min = {low}, max = {high})"
                )));
            }
        }
        let dx = domain.voxel_size();
        if !dx.is_finite() || dx <= 0.0 {
            return Err(FluidError::InvalidConfig(format!(
                "derived voxel size {dx} must be finite and positive"
            )));
        }
        // True rest volume of one seeded particle (m^3): the mass below is
        // `rest_density * dx^3 / particles_per_cell`, so the Tait weak-compressibility
        // EOS in `liquid_p2g.wgsl` (`(mass / volume) / rest_density`) sees exactly 1.0
        // at rest instead of a hardcoded 1.0 m^3 that disabled the EOS.
        let rest_volume =
            positive_f32(f64::from(dx).powi(3) / f64::from(particles_per_cell.max(1)));
        let density = domain.liquid.rest_density;
        if !density.is_finite() || density <= 0.0 {
            return Err(FluidError::InvalidConfig(format!(
                "liquid.rest_density = {density} must be finite and positive"
            )));
        }
        if !domain.max_speed.is_finite() || domain.max_speed <= 0.0 {
            return Err(FluidError::InvalidConfig(format!(
                "max_speed = {} must be finite and positive",
                domain.max_speed
            )));
        }
        if domain.liquid.max_particles == 0 {
            return Err(FluidError::InvalidConfig(
                "liquid.max_particles must be >= 1 to emit particles".into(),
            ));
        }
        Ok(Self {
            min: domain.domain_min,
            max: domain.domain_max,
            dx,
            half_cell: 0.5 * dx,
            up: up_direction(domain),
            rest_density: density,
            rest_volume,
            max_speed: domain.max_speed,
            capacity: domain.liquid.max_particles as usize,
        })
    }

    /// Mass per seeded particle so that `particles_per_cell` particles fill one voxel at rest density.
    fn mass_for(&self, particles_per_cell: u32) -> f32 {
        let cell_volume = f64::from(self.dx).powi(3);
        positive_f32(
            f64::from(self.rest_density) * cell_volume / f64::from(particles_per_cell.max(1)),
        )
    }

    /// Clamp a sample into the domain AABB, rejecting anything more than half a voxel outside.
    fn clamped_point(&self, point: [f32; 3]) -> Option<[f32; 3]> {
        let mut clamped = [0.0f32; 3];
        for axis in 0..3 {
            let value = point[axis];
            if !value.is_finite() {
                return None;
            }
            if value < self.min[axis] - self.half_cell || value > self.max[axis] + self.half_cell {
                return None;
            }
            clamped[axis] = value.clamp(self.min[axis], self.max[axis]);
        }
        Some(clamped)
    }

    /// Sanitize and clamp a seeded velocity to `domain.max_speed`.
    fn limit_velocity(&self, mut velocity: [f32; 3]) -> [f32; 3] {
        for component in &mut velocity {
            if !component.is_finite() {
                *component = 0.0;
            }
        }
        let speed = vec_norm(velocity);
        if speed > self.max_speed && speed > f32::MIN_POSITIVE {
            let scale = self.max_speed / speed;
            velocity[0] *= scale;
            velocity[1] *= scale;
            velocity[2] *= scale;
        }
        velocity
    }
}

/// Equal-volume Cartesian strata: a wide shallow bath needs many more
/// samples across than through its depth. Distribute the integer remainder
/// across rows and slabs instead of clipping the last side. The source
/// volume, count, velocity and random stream are unchanged.
fn box_strata(
    out: &mut Vec<GpuParticle>,
    geometry: &DomainGeometry,
    ctx: &SeedCtx,
    min: [f32; 3],
    size: [f32; 3],
    count: usize,
    vel: [f32; 3],
) {
    let spacing = (size.iter().product::<f32>() / count as f32).cbrt();
    let nz = ((size[2] / spacing).round() as usize).clamp(1, count);
    for z in 0..nz {
        let first = count * z / nz;
        let slab = count * (z + 1) / nz - first;
        let nx = ((size[0] / spacing).round() as usize).clamp(1, slab);
        for x in 0..nx {
            let start = slab * x / nx;
            let ny = slab * (x + 1) / nx - start;
            for y in 0..ny {
                let i = first + start + y;
                let f = |axis: usize, row: usize, n: usize| {
                    // Quiet start at a prescribed planar interface. Jitter
                    // tangentially there, but keep the first normal moment
                    // close to the authored liquid/air crossing.
                    let a = ctx.frac(0, 1, i, axis) - 0.5;
                    let taper = if row == 0 || row + 1 == n { 0.12 } else { 1.0 };
                    0.5 + a * taper
                };
                let local = [
                    (start as f32 + f(0, x, nx) * ny as f32) / slab as f32,
                    (y as f32 + f(1, y, ny)) / ny as f32,
                    (first as f32 + f(2, z, nz) * slab as f32) / count as f32,
                ];
                push_particle(
                    out,
                    geometry,
                    ctx.mass,
                    std::array::from_fn(|k| min[k] + local[k] * size[k]),
                    vel,
                );
            }
        }
    }
}
fn push_particle(
    out: &mut Vec<GpuParticle>,
    geometry: &DomainGeometry,
    mass: f32,
    position: [f32; 3],
    velocity: [f32; 3],
) {
    let Some(point) = geometry.clamped_point(position) else {
        return;
    };
    let velocity = geometry.limit_velocity(velocity);
    out.push(GpuParticle {
        pos_mass: [point[0], point[1], point[2], mass],
        vel_vol: [velocity[0], velocity[1], velocity[2], geometry.rest_volume],
        c0_wet: [0.0, 0.0, 0.0, 0.0],
        c1_age: [0.0, 0.0, 0.0, 0.0],
        c2_flags: [0.0, 0.0, 0.0, f32::from_bits(PARTICLE_FLAG_ACTIVE)],
    });
}
// ---------------------------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::LiquidConfig;

    pub(super) fn test_domain() -> DomainConfig {
        DomainConfig {
            resolution: [32, 32, 32],
            domain_min: [-1.0, -1.0, -1.0],
            domain_max: [1.0, 1.0, 1.0],
            ..DomainConfig::default()
        }
    }

    pub(super) fn emitter(shape: LiquidEmitterShape) -> LiquidEmitter {
        LiquidEmitter {
            keyframes: Vec::new(),
            phase: None,
            id: "test-emitter".to_string(),
            shape,
            initial_velocity: [0.0; 3],
            continuous: true,
            particles_per_cell: 4,
            start_frame: 0,
            end_frame: None,
            jitter: 1.0,
            enabled: true,
        }
    }

    fn gas_emitter(shape: GasEmitterShape) -> GasEmitter {
        GasEmitter {
            id: "gas".to_string(),
            shape,
            density: 1.5,
            temperature_k: 1200.0,
            fuel: 0.8,
            speed: 2.0,
            emission_rate: 3.0,
            start_frame: 0,
            end_frame: None,
            enabled: true,
        }
    }

    pub(super) fn position(particle: &GpuParticle) -> [f32; 3] {
        [
            particle.pos_mass[0],
            particle.pos_mass[1],
            particle.pos_mass[2],
        ]
    }

    pub(super) fn velocity(particle: &GpuParticle) -> [f32; 3] {
        [
            particle.vel_vol[0],
            particle.vel_vol[1],
            particle.vel_vol[2],
        ]
    }

    pub(super) fn assert_finite(particle: &GpuParticle) {
        for component in [
            particle.pos_mass,
            particle.vel_vol,
            particle.c0_wet,
            particle.c1_age,
            particle.c2_flags,
        ] {
            for value in component {
                assert!(value.is_finite(), "non-finite particle component: {value}");
            }
        }
        assert_eq!(
            particle.c2_flags[3].to_bits() & 1,
            1,
            "active flag must be set"
        );
    }

    fn quadratic_quad() -> LiquidEmitterShape {
        LiquidEmitterShape::MeshSurface {
            vertices: vec![
                [-0.5, -0.5, 0.0],
                [0.5, -0.5, 0.0],
                [0.5, 0.5, 0.0],
                [-0.5, 0.5, 0.0],
            ],
            triangles: vec![[0, 1, 2], [0, 2, 3]],
        }
    }

    #[test]
    fn sphere_seeds_inside_shape_and_domain_with_mass_and_flags() {
        let domain = test_domain();
        let emitter = emitter(LiquidEmitterShape::Sphere {
            center: [0.1, -0.2, 0.05],
            radius: 0.5,
        });
        let particles = emitter.emit_particles(&domain, 0, 7, 4096).expect("emit");
        assert!(!particles.is_empty());
        let desired = emitter
            .shape
            .desired_count(f64::from(domain.voxel_size()), 4.0, 0.0);
        let budget = desired.min(4096.0);
        assert!((particles.len() as f64) <= budget + 1.0);
        assert!(
            (particles.len() as f64) >= budget * 0.8,
            "only {} of {budget} particles seeded",
            particles.len()
        );

        let cell_volume = f64::from(domain.voxel_size()).powi(3);
        let expected_mass = f64::from(domain.liquid.rest_density) * cell_volume / 4.0;
        for particle in &particles {
            assert_finite(particle);
            let offset = sub(position(particle), [0.1, -0.2, 0.05]);
            assert!(vec_norm(offset) <= 0.5 + 1.0e-5, "particle outside sphere");
            let pos = position(particle);
            for ((&p, &lo), &hi) in pos
                .iter()
                .zip(domain.domain_min.iter())
                .zip(domain.domain_max.iter())
            {
                assert!(p >= lo - 1.0e-6);
                assert!(p <= hi + 1.0e-6);
            }
            let mass = f64::from(particle.pos_mass[3]);
            assert!((mass - expected_mass).abs() <= expected_mass * 1.0e-6);
            let expected_vol = domain.voxel_size().powi(3) / 4.0;
            assert!((particle.vel_vol[3] - expected_vol).abs() < 1.0e-6);
        }
    }

    #[test]
    fn identical_seed_reproduces_identical_particles() {
        let domain = test_domain();
        let emitter = emitter(LiquidEmitterShape::Cylinder {
            center: [0.0; 3],
            radius: 0.4,
            height: 0.8,
        });
        let first = emitter
            .emit_particles(&domain, 3, 0xDEAD_BEEF, 500)
            .expect("emit");
        let second = emitter
            .emit_particles(&domain, 3, 0xDEAD_BEEF, 500)
            .expect("emit");
        assert_eq!(first.len(), second.len());
        for (a, b) in first.iter().zip(second.iter()) {
            assert_eq!(a.pos_mass, b.pos_mass);
            assert_eq!(a.vel_vol, b.vel_vol);
        }
        let other = emitter
            .emit_particles(&domain, 3, 0xDEAD_BEEE, 500)
            .expect("emit");
        assert!(
            first
                .iter()
                .zip(other.iter())
                .any(|(a, b)| a.pos_mass != b.pos_mass),
            "different seeds must decorrelate positions"
        );
        let later_frame = emitter
            .emit_particles(&domain, 4, 0xDEAD_BEEF, 500)
            .expect("emit");
        assert_eq!(first.len(), later_frame.len());
    }

    #[test]
    fn zero_jitter_removes_seed_dependence() {
        let domain = test_domain();
        let mut emitter = emitter(LiquidEmitterShape::Box {
            min: [-0.5, -0.5, -0.5],
            max: [0.5, 0.5, 0.5],
        });
        emitter.jitter = 0.0;
        let a = emitter.emit_particles(&domain, 0, 11, 200).expect("emit");
        let b = emitter.emit_particles(&domain, 0, 9999, 200).expect("emit");
        assert!(!a.is_empty());
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b.iter()) {
            assert_eq!(x.pos_mass, y.pos_mass);
        }
    }

    #[test]
    fn emission_respects_max_to_emit_and_domain_capacity() {
        let domain = test_domain();
        let emitter = emitter(LiquidEmitterShape::Box {
            min: [-0.5, -0.5, -0.5],
            max: [0.5, 0.5, 0.5],
        });
        let limited = emitter.emit_particles(&domain, 0, 1, 10).expect("emit");
        assert!(!limited.is_empty());
        assert!(limited.len() <= 10);

        let tiny = DomainConfig {
            liquid: LiquidConfig {
                max_particles: 7,
                ..LiquidConfig::default()
            },
            ..test_domain()
        };
        let capped = emitter.emit_particles(&tiny, 0, 1, 100_000).expect("emit");
        assert!(!capped.is_empty());
        assert!(capped.len() <= 7);

        assert!(
            emitter
                .emit_particles(&domain, 0, 1, 0)
                .expect("emit")
                .is_empty()
        );
    }

    #[test]
    fn frame_window_and_burst_semantics_are_honoured() {
        let domain = test_domain();
        let mut emitter = emitter(LiquidEmitterShape::Sphere {
            center: [0.0; 3],
            radius: 0.4,
        });
        emitter.start_frame = 5;
        emitter.end_frame = Some(9);
        emitter.continuous = false;

        assert!(!emitter.is_active(4));
        assert!(emitter.is_active(5));
        assert!(!emitter.is_active(6));
        assert!(
            emitter
                .emit_particles(&domain, 4, 1, 32)
                .expect("emit")
                .is_empty()
        );
        assert!(
            !emitter
                .emit_particles(&domain, 5, 1, 32)
                .expect("emit")
                .is_empty()
        );
        assert!(
            emitter
                .emit_particles(&domain, 6, 1, 32)
                .expect("emit")
                .is_empty()
        );
        assert!(
            emitter
                .emit_particles(&domain, 10, 1, 32)
                .expect("emit")
                .is_empty()
        );

        emitter.continuous = true;
        assert!(
            !emitter
                .emit_particles(&domain, 6, 1, 32)
                .expect("emit")
                .is_empty()
        );
        assert!(
            !emitter
                .emit_particles(&domain, 9, 1, 32)
                .expect("emit")
                .is_empty()
        );
        assert!(
            emitter
                .emit_particles(&domain, 10, 1, 32)
                .expect("emit")
                .is_empty()
        );

        emitter.end_frame = None;
        assert!(
            !emitter
                .emit_particles(&domain, 500, 1, 32)
                .expect("emit")
                .is_empty()
        );

        emitter.enabled = false;
        assert!(!emitter.is_active(9));
        assert!(
            emitter
                .emit_particles(&domain, 9, 1, 32)
                .expect("emit")
                .is_empty()
        );
    }

    #[test]
    fn box_emission_stays_inside_the_box() {
        let domain = test_domain();
        let min = [-0.6, -0.4, -0.8];
        let max = [0.3, 0.4, -0.2];
        let emitter = emitter(LiquidEmitterShape::Box { min, max });
        let particles = emitter.emit_particles(&domain, 0, 3, 4096).expect("emit");
        assert!(!particles.is_empty());
        for particle in &particles {
            assert_finite(particle);
            let pos = position(particle);
            for axis in 0..3 {
                assert!(pos[axis] >= min[axis] - 1.0e-6);
                assert!(pos[axis] <= max[axis] + 1.0e-6);
            }
        }
    }

    #[test]
    fn cylinder_emission_stays_inside_radius_and_height() {
        let domain = test_domain();
        let center = [0.0, 0.5, 0.0];
        let radius = 0.6;
        let height = 1.0;
        let emitter = emitter(LiquidEmitterShape::Cylinder {
            center,
            radius,
            height,
        });
        let particles = emitter.emit_particles(&domain, 0, 5, 4096).expect("emit");
        assert!(!particles.is_empty());
        for particle in &particles {
            assert_finite(particle);
            let pos = position(particle);
            let radial = ((pos[0] - center[0]).powi(2) + (pos[2] - center[2]).powi(2)).sqrt();
            assert!(radial <= radius + 1.0e-5);
            assert!(pos[1] >= center[1] - height * 0.5 - 1.0e-5);
            assert!(pos[1] <= center[1] + height * 0.5 + 1.0e-5);
        }
    }

    #[test]
    fn jet_emission_follows_normalized_direction() {
        let domain = test_domain();
        let origin = [-0.6, -0.4, 0.0];
        let direction = [2.0, 1.0, 0.0];
        let radius = 0.2;
        let emitter = emitter(LiquidEmitterShape::Jet {
            origin,
            direction,
            radius,
        });
        let particles = emitter.emit_particles(&domain, 0, 8, 2048).expect("emit");
        assert!(!particles.is_empty());
        let axis = normalize_or(direction, [0.0, 0.0, 1.0]);
        let length = JET_STUB_RADII * radius;
        for particle in &particles {
            assert_finite(particle);
            let offset = sub(position(particle), origin);
            let axial = offset[0] * axis[0] + offset[1] * axis[1] + offset[2] * axis[2];
            assert!(axial >= -1.0e-5);
            assert!(axial <= length + 1.0e-5);
            let radial = sub(offset, [axis[0] * axial, axis[1] * axial, axis[2] * axial]);
            assert!(vec_norm(radial) <= radius + 1.0e-5);
        }
    }

    #[test]
    fn crown_ring_stays_on_the_torus_and_splashes_outward_and_upward() {
        let domain = test_domain();
        let center = [0.0, 0.0, 0.0];
        let major_radius = 0.5;
        let tube_radius = 0.1;
        let emitter = emitter(LiquidEmitterShape::CrownRing {
            center,
            major_radius,
            tube_radius,
            outward_speed: 2.0,
            upward_speed: 3.0,
        });
        let particles = emitter.emit_particles(&domain, 0, 13, 4096).expect("emit");
        assert!(!particles.is_empty());
        let up = up_direction(&domain);
        assert!((up[2] - 1.0).abs() < 1.0e-6, "default gravity is -Z");
        for particle in &particles {
            assert_finite(particle);
            let offset = sub(position(particle), center);
            let lift = offset[0] * up[0] + offset[1] * up[1] + offset[2] * up[2];
            let radial = sub(offset, [up[0] * lift, up[1] * lift, up[2] * lift]);
            let radial_length = vec_norm(radial);
            assert!(radial_length > 1.0e-6);
            let tube_distance = ((radial_length - major_radius).powi(2) + lift * lift).sqrt();
            assert!(
                tube_distance <= tube_radius + 1.0e-5,
                "particle off the torus: {tube_distance}"
            );

            let particle_velocity = velocity(particle);
            let upward = particle_velocity[0] * up[0]
                + particle_velocity[1] * up[1]
                + particle_velocity[2] * up[2];
            let radial_unit = [
                radial[0] / radial_length,
                radial[1] / radial_length,
                radial[2] / radial_length,
            ];
            let outward = particle_velocity[0] * radial_unit[0]
                + particle_velocity[1] * radial_unit[1]
                + particle_velocity[2] * radial_unit[2];
            assert!((upward - 3.0).abs() < 1.0e-4);
            assert!((outward - 2.0).abs() < 1.0e-4);
        }
    }

    #[test]
    fn wall_splat_stays_on_the_wall_plane_and_ejects_outward() {
        let domain = test_domain();
        let origin = [0.0, 0.0, 0.4];
        let normal = [0.0, 0.0, -2.0];
        let radius = 0.3;
        let speed = 4.0;
        let spread = 0.5;
        let emitter = emitter(LiquidEmitterShape::WallSplat {
            origin,
            target_normal: normal,
            radius,
            speed,
            spread_angle_rad: spread,
        });
        let particles = emitter.emit_particles(&domain, 0, 21, 4096).expect("emit");
        assert!(!particles.is_empty());
        let unit_normal = normalize_or(normal, [0.0, 1.0, 0.0]);
        let half_cell = 0.5 * domain.voxel_size();
        for particle in &particles {
            assert_finite(particle);
            let offset = sub(position(particle), origin);
            let normal_offset = offset[0] * unit_normal[0]
                + offset[1] * unit_normal[1]
                + offset[2] * unit_normal[2];
            assert!(normal_offset.abs() <= half_cell + 1.0e-5);
            let in_plane = sub(
                offset,
                [
                    unit_normal[0] * normal_offset,
                    unit_normal[1] * normal_offset,
                    unit_normal[2] * normal_offset,
                ],
            );
            assert!(vec_norm(in_plane) <= radius + 1.0e-5);

            let particle_velocity = velocity(particle);
            let outgoing = particle_velocity[0] * unit_normal[0]
                + particle_velocity[1] * unit_normal[1]
                + particle_velocity[2] * unit_normal[2];
            assert!((outgoing - speed * spread.cos()).abs() < 1.0e-4);
            let tangential = sub(
                particle_velocity,
                [
                    unit_normal[0] * outgoing,
                    unit_normal[1] * outgoing,
                    unit_normal[2] * outgoing,
                ],
            );
            assert!((vec_norm(tangential) - speed * spread.sin()).abs() < 1.0e-4);
        }
    }

    #[test]
    fn mesh_emission_lies_on_the_triangles_and_covers_both_halves() {
        let domain = test_domain();
        let emitter = emitter(quadratic_quad());
        let particles = emitter
            .emit_particles(&domain, 0, 31, 100_000)
            .expect("emit");
        assert!(particles.len() >= 1000, "suspiciously few mesh particles");
        let half_cell = 0.5 * domain.voxel_size();
        let mut below = 0usize;
        let mut above = 0usize;
        for particle in &particles {
            assert_finite(particle);
            let pos = position(particle);
            assert!(pos[2].abs() <= half_cell + 1.0e-5);
            assert!((-0.5 - 1.0e-5..=0.5 + 1.0e-5).contains(&pos[0]));
            assert!((-0.5 - 1.0e-5..=0.5 + 1.0e-5).contains(&pos[1]));
            if pos[1] < pos[0] {
                below += 1;
            } else {
                above += 1;
            }
        }
        assert!(below > 0 && above > 0, "area weighting missed a triangle");
    }

    #[test]
    fn samples_more_than_half_a_voxel_outside_the_domain_are_discarded() {
        let domain = test_domain();
        let far_away = emitter(LiquidEmitterShape::Sphere {
            center: [5.0, 5.0, 5.0],
            radius: 0.25,
        });
        assert!(
            far_away
                .emit_particles(&domain, 0, 1, 128)
                .expect("emit")
                .is_empty()
        );

        let straddling = emitter(LiquidEmitterShape::Sphere {
            center: [1.0, 0.0, 0.0],
            radius: 0.5,
        });
        let particles = straddling
            .emit_particles(&domain, 0, 1, 4096)
            .expect("emit");
        assert!(!particles.is_empty());
        for particle in &particles {
            assert_finite(particle);
            let pos = position(particle);
            assert!(pos[0] <= domain.domain_max[0] + 1.0e-6);
            assert!(pos[0] >= domain.domain_min[0] - 1.0e-6);
        }
    }

    #[test]
    fn initial_velocity_is_clamped_to_domain_max_speed() {
        let domain = test_domain();
        let mut emitter = emitter(LiquidEmitterShape::Sphere {
            center: [0.0; 3],
            radius: 0.4,
        });
        emitter.initial_velocity = [1.0e3, 0.0, 0.0];
        let particles = emitter.emit_particles(&domain, 0, 1, 64).expect("emit");
        assert!(!particles.is_empty());
        for particle in &particles {
            let v = velocity(particle);
            assert!(vec_norm(v) <= domain.max_speed + 1.0e-3);
            assert!((v[0] - domain.max_speed).abs() < 1.0e-2);
        }
    }

    #[test]
    fn every_liquid_shape_produces_finite_particles() {
        let domain = test_domain();
        let shapes = vec![
            LiquidEmitterShape::Sphere {
                center: [0.0; 3],
                radius: 0.3,
            },
            LiquidEmitterShape::Box {
                min: [-0.2, -0.2, -0.2],
                max: [0.2, 0.2, 0.2],
            },
            LiquidEmitterShape::Cylinder {
                center: [0.0; 3],
                radius: 0.2,
                height: 0.3,
            },
            LiquidEmitterShape::Jet {
                origin: [0.0; 3],
                direction: [0.0, 0.0, 1.0],
                radius: 0.1,
            },
            LiquidEmitterShape::CrownRing {
                center: [0.0; 3],
                major_radius: 0.3,
                tube_radius: 0.05,
                outward_speed: 1.0,
                upward_speed: 1.0,
            },
            LiquidEmitterShape::WallSplat {
                origin: [0.0, 0.0, 0.0],
                target_normal: [1.0, 0.0, 0.0],
                radius: 0.2,
                speed: 2.0,
                spread_angle_rad: 0.3,
            },
            quadratic_quad(),
        ];
        for shape in shapes {
            let emitter = emitter(shape.clone());
            let particles = emitter
                .emit_particles(&domain, 0, 0x1234_5678, 512)
                .expect("emit");
            assert!(!particles.is_empty(), "shape {shape:?} seeded nothing");
            for particle in &particles {
                assert_finite(particle);
            }
        }
    }

    #[test]
    fn liquid_emitters_reject_invalid_configurations() {
        let base = emitter(LiquidEmitterShape::Sphere {
            center: [0.0; 3],
            radius: 0.5,
        });
        base.validate().expect("baseline emitter must validate");

        let mut cases: Vec<LiquidEmitter> = Vec::new();

        let mut case = base.clone();
        case.id = "  ".to_string();
        cases.push(case);

        let mut case = base.clone();
        case.id = "x".repeat(512);
        cases.push(case);

        for radius in [0.0f32, -0.5, f32::NAN, f32::INFINITY] {
            let mut case = base.clone();
            case.shape = LiquidEmitterShape::Sphere {
                center: [0.0; 3],
                radius,
            };
            cases.push(case);
        }

        let mut case = base.clone();
        case.shape = LiquidEmitterShape::Sphere {
            center: [f32::NAN, 0.0, 0.0],
            radius: 0.5,
        };
        cases.push(case);

        let mut case = base.clone();
        case.shape = LiquidEmitterShape::Box {
            min: [0.5, 0.0, 0.0],
            max: [-0.5, 1.0, 1.0],
        };
        cases.push(case);

        let mut case = base.clone();
        case.shape = LiquidEmitterShape::Box {
            min: [0.0, 0.0, 0.0],
            max: [0.0, 0.5, 0.5],
        };
        cases.push(case);

        let mut case = base.clone();
        case.shape = LiquidEmitterShape::Cylinder {
            center: [0.0; 3],
            radius: 0.2,
            height: 0.0,
        };
        cases.push(case);

        let mut case = base.clone();
        case.shape = LiquidEmitterShape::Jet {
            origin: [0.0; 3],
            direction: [0.0, 0.0, 0.0],
            radius: 0.1,
        };
        cases.push(case);

        let mut case = base.clone();
        case.shape = LiquidEmitterShape::Jet {
            origin: [0.0; 3],
            direction: [f32::NAN, 0.0, 1.0],
            radius: 0.1,
        };
        cases.push(case);

        let mut case = base.clone();
        case.shape = LiquidEmitterShape::CrownRing {
            center: [0.0; 3],
            major_radius: 0.5,
            tube_radius: 0.6,
            outward_speed: 1.0,
            upward_speed: 1.0,
        };
        cases.push(case);

        let mut case = base.clone();
        case.shape = LiquidEmitterShape::CrownRing {
            center: [0.0; 3],
            major_radius: 0.5,
            tube_radius: 0.1,
            outward_speed: 1.0e6,
            upward_speed: 1.0,
        };
        cases.push(case);

        let mut case = base.clone();
        case.shape = LiquidEmitterShape::WallSplat {
            origin: [0.0; 3],
            target_normal: [1.0, 0.0, 0.0],
            radius: 0.2,
            speed: 1.0,
            spread_angle_rad: 3.0,
        };
        cases.push(case);

        let mut case = base.clone();
        case.shape = LiquidEmitterShape::WallSplat {
            origin: [0.0; 3],
            target_normal: [1.0, 0.0, 0.0],
            radius: 0.2,
            speed: f32::NAN,
            spread_angle_rad: 0.5,
        };
        cases.push(case);

        let mut case = base.clone();
        case.shape = LiquidEmitterShape::WallSplat {
            origin: [0.0; 3],
            target_normal: [0.0, 0.0, 0.0],
            radius: 0.2,
            speed: 1.0,
            spread_angle_rad: 0.5,
        };
        cases.push(case);

        let mut case = base.clone();
        case.shape = LiquidEmitterShape::MeshSurface {
            vertices: vec![],
            triangles: vec![[0, 0, 0]],
        };
        cases.push(case);

        let mut case = base.clone();
        case.shape = LiquidEmitterShape::MeshSurface {
            vertices: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            triangles: vec![[0, 1, 9]],
        };
        cases.push(case);

        let mut case = base.clone();
        case.shape = LiquidEmitterShape::MeshSurface {
            vertices: vec![[0.0; 3], [0.0; 3], [0.0; 3]],
            triangles: vec![[0, 1, 2]],
        };
        cases.push(case);

        let mut case = base.clone();
        case.particles_per_cell = 0;
        cases.push(case);

        for jitter in [-0.01f32, 1.5, f32::NAN] {
            let mut case = base.clone();
            case.jitter = jitter;
            cases.push(case);
        }

        let mut case = base.clone();
        case.end_frame = Some(1);
        case.start_frame = 4;
        cases.push(case);

        let mut case = base.clone();
        case.initial_velocity = [1.0e5, 0.0, 0.0];
        cases.push(case);

        let mut case = base.clone();
        case.initial_velocity = [f32::NAN, 0.0, 0.0];
        cases.push(case);

        for (index, case) in cases.iter().enumerate() {
            assert!(
                case.validate().is_err(),
                "invalid liquid case {index} was accepted"
            );
        }
    }

    #[test]
    fn high_particles_per_cell_seeds_matching_rest_volume() {
        let domain = test_domain();
        let mut emitter = emitter(LiquidEmitterShape::Box {
            min: [-0.5, -0.5, -0.5],
            max: [0.5, 0.5, 0.5],
        });
        emitter.particles_per_cell = 10_000;
        emitter.validate().expect("particles_per_cell above the old cap");
        let particles = emitter
            .emit_particles(&domain, 0, 7, 64)
            .expect("emit");
        assert!(!particles.is_empty());
        let expected_volume = domain.voxel_size().powi(3) / 10_000.0;
        for particle in &particles {
            assert_finite(particle);
            assert!((particle.vel_vol[3] - expected_volume).abs() <= expected_volume * 1e-5);
        }
    }

    #[test]
    fn mesh_topology_errors_are_reported_as_invalid_geometry() {
        let mut emitter = emitter(LiquidEmitterShape::MeshSurface {
            vertices: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            triangles: vec![[0, 1, 7]],
        });
        assert!(matches!(
            emitter.validate(),
            Err(FluidError::InvalidGeometry(_))
        ));
        emitter.shape = LiquidEmitterShape::MeshSurface {
            vertices: vec![[0.0; 3], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
            triangles: vec![[0, 1, 2]],
        };
        assert!(matches!(
            emitter.validate(),
            Err(FluidError::InvalidGeometry(_))
        ));
    }

    #[test]
    fn emit_rejects_gas_only_and_malformed_domains() {
        let emitter = emitter(LiquidEmitterShape::Sphere {
            center: [0.0; 3],
            radius: 0.4,
        });
        let gas_domain = DomainConfig {
            mode: SolverMode::Gas,
            ..test_domain()
        };
        assert!(matches!(
            emitter.emit_particles(&gas_domain, 0, 1, 16),
            Err(FluidError::InvalidConfig(_))
        ));

        let flat_domain = DomainConfig {
            domain_max: [1.0, 1.0, -1.0],
            ..test_domain()
        };
        assert!(matches!(
            emitter.emit_particles(&flat_domain, 0, 1, 16),
            Err(FluidError::InvalidConfig(_))
        ));

        let mut zero_resolution = test_domain();
        zero_resolution.resolution = [0, 32, 32];
        assert!(matches!(
            emitter.emit_particles(&zero_resolution, 0, 1, 16),
            Err(FluidError::InvalidConfig(_))
        ));
    }

    #[test]
    fn liquid_shape_and_emitter_round_trip_through_serde() {
        let shapes = vec![
            LiquidEmitterShape::Sphere {
                center: [0.1, 0.2, 0.3],
                radius: 0.4,
            },
            LiquidEmitterShape::Box {
                min: [-1.0, -2.0, -3.0],
                max: [1.0, 2.0, 3.0],
            },
            LiquidEmitterShape::Cylinder {
                center: [0.0; 3],
                radius: 0.5,
                height: 1.5,
            },
            LiquidEmitterShape::Jet {
                origin: [0.0; 3],
                direction: [0.0, 0.0, 1.0],
                radius: 0.2,
            },
            LiquidEmitterShape::CrownRing {
                center: [0.0; 3],
                major_radius: 0.5,
                tube_radius: 0.1,
                outward_speed: 2.0,
                upward_speed: 3.0,
            },
            LiquidEmitterShape::WallSplat {
                origin: [0.0; 3],
                target_normal: [1.0, 0.0, 0.0],
                radius: 0.2,
                speed: 4.0,
                spread_angle_rad: 0.5,
            },
            quadratic_quad(),
        ];
        for shape in shapes {
            let json = serde_json::to_string(&shape).expect("serialize shape");
            let decoded: LiquidEmitterShape =
                serde_json::from_str(&json).expect("deserialize shape");
            assert_eq!(decoded, shape);
        }

        let emitter = emitter(LiquidEmitterShape::CrownRing {
            center: [0.0; 3],
            major_radius: 0.5,
            tube_radius: 0.1,
            outward_speed: 2.0,
            upward_speed: 3.0,
        });
        let json = serde_json::to_string(&emitter).expect("serialize emitter");
        let decoded: LiquidEmitter = serde_json::from_str(&json).expect("deserialize emitter");
        assert_eq!(decoded, emitter);
    }

    #[test]
    fn stratification_respects_targets() {
        for target in [
            0usize, 1, 2, 3, 4, 5, 7, 8, 9, 10, 15, 16, 27, 64, 99, 100, 255, 1000, 4096, 12_345,
        ] {
            let [a, b, c] = strata3(target);
            let product = a * b * c;
            assert!(a >= 1 && b >= 1 && c >= 1);
            assert!(product <= target.max(1));
            if target >= 8 {
                assert!(
                    product as f64 >= 0.8 * target as f64,
                    "strata3({target}) = {a}x{b}x{c} wastes too many samples"
                );
            }

            let [radial, azimuth] = strata2(target);
            assert!(radial >= 1 && azimuth >= 1);
            assert!(radial * azimuth <= target.max(1));
        }
    }

    #[test]
    fn gas_emitters_pack_all_shapes_into_gpu_layout() {
        let sphere = gas_emitter(GasEmitterShape::Sphere {
            center: [0.0, 0.0, 0.5],
            radius: 0.25,
        });
        let gpu = sphere.to_gpu(3, 77);
        assert_eq!(gpu.shape_flags, [0, 1, 77, 0]);
        assert_eq!(gpu.pos_radius, [0.0, 0.0, 0.5, 0.25]);
        assert_eq!(gpu.extents_rate, [0.25, 0.25, 0.25, 3.0]);
        assert_eq!(gpu.fields, [1.5, 1200.0, 0.8, 2.0]);

        let box_emitter = gas_emitter(GasEmitterShape::Box {
            center: [1.0, 2.0, 3.0],
            half_extents: [0.2, 0.3, 0.4],
        });
        let gpu = box_emitter.to_gpu(0, 5);
        assert_eq!(gpu.shape_flags[0], 1);
        assert_eq!(gpu.pos_radius[0..3], [1.0, 2.0, 3.0]);
        assert!((gpu.pos_radius[3] - 0.29f32.sqrt()).abs() < 1.0e-6);
        assert_eq!(gpu.extents_rate, [0.2, 0.3, 0.4, 3.0]);

        let cylinder = gas_emitter(GasEmitterShape::Cylinder {
            center: [0.0; 3],
            radius: 0.3,
            half_height: 0.6,
        });
        let gpu = cylinder.to_gpu(0, 5);
        assert_eq!(gpu.shape_flags[0], 2);
        assert_eq!(gpu.pos_radius, [0.0, 0.0, 0.0, 0.3]);
        assert_eq!(gpu.extents_rate, [0.3, 0.6, 0.3, 3.0]);

        let jet = gas_emitter(GasEmitterShape::Jet {
            origin: [0.0; 3],
            direction: [0.0, 2.0, 0.0],
            radius: 0.25,
        });
        let gpu = jet.to_gpu(0, 5);
        assert_eq!(gpu.shape_flags[0], 3);
        assert_eq!(gpu.pos_radius, [0.0, 0.0, 0.0, 0.25]);
        assert_eq!(gpu.extents_rate, [0.0, 1.0, 0.0, 3.0]);
    }

    #[test]
    fn gas_emitter_activity_window_and_sanitization() {
        let mut emitter = gas_emitter(GasEmitterShape::Sphere {
            center: [0.0; 3],
            radius: 0.2,
        });
        emitter.start_frame = 2;
        emitter.end_frame = Some(4);
        assert_eq!(emitter.to_gpu(1, 9).shape_flags[1], 0);
        assert_eq!(emitter.to_gpu(2, 9).shape_flags[1], 1);
        assert_eq!(emitter.to_gpu(4, 9).shape_flags[1], 1);
        assert_eq!(emitter.to_gpu(5, 9).shape_flags[1], 0);
        assert!(emitter.is_active(3));
        assert!(!emitter.is_active(1));

        emitter.enabled = false;
        assert_eq!(emitter.to_gpu(3, 9).shape_flags[1], 0);

        let broken = GasEmitter {
            density: f32::NAN,
            temperature_k: f32::NAN,
            fuel: f32::INFINITY,
            speed: -5.0,
            emission_rate: f32::NAN,
            ..gas_emitter(GasEmitterShape::Sphere {
                center: [0.0; 3],
                radius: 0.2,
            })
        };
        let gpu = broken.to_gpu(0, 1);
        for value in gpu
            .pos_radius
            .iter()
            .chain(gpu.extents_rate.iter())
            .chain(gpu.fields.iter())
        {
            assert!(value.is_finite(), "gas emitter packed a non-finite value");
        }
        assert_eq!(gpu.fields[0], 0.0);
        assert_eq!(gpu.fields[1], 1.0);
        assert_eq!(gpu.fields[3], 0.0);
    }

    #[test]
    fn gas_emitters_reject_invalid_configurations() {
        let base = gas_emitter(GasEmitterShape::Sphere {
            center: [0.0; 3],
            radius: 0.2,
        });
        base.validate().expect("baseline gas emitter must validate");

        let mut cases: Vec<GasEmitter> = Vec::new();

        let mut case = base.clone();
        case.id = String::new();
        cases.push(case);

        let mut case = base.clone();
        case.shape = GasEmitterShape::Sphere {
            center: [0.0; 3],
            radius: 0.0,
        };
        cases.push(case);

        let mut case = base.clone();
        case.shape = GasEmitterShape::Box {
            center: [0.0; 3],
            half_extents: [0.2, 0.0, 0.2],
        };
        cases.push(case);

        let mut case = base.clone();
        case.shape = GasEmitterShape::Cylinder {
            center: [0.0; 3],
            radius: 0.2,
            half_height: -1.0,
        };
        cases.push(case);

        let mut case = base.clone();
        case.shape = GasEmitterShape::Jet {
            origin: [0.0; 3],
            direction: [0.0; 3],
            radius: 0.2,
        };
        cases.push(case);

        for density in [f32::NAN, -1.0, 1.0e6] {
            let mut case = base.clone();
            case.density = density;
            cases.push(case);
        }

        for temperature in [0.0f32, 1.0e4, f32::NAN] {
            let mut case = base.clone();
            case.temperature_k = temperature;
            cases.push(case);
        }

        let mut case = base.clone();
        case.fuel = -0.1;
        cases.push(case);

        let mut case = base.clone();
        case.speed = -0.1;
        cases.push(case);

        let mut case = base.clone();
        case.emission_rate = f32::NAN;
        cases.push(case);

        let mut case = base.clone();
        case.start_frame = 10;
        case.end_frame = Some(9);
        cases.push(case);

        for (index, case) in cases.iter().enumerate() {
            assert!(
                case.validate().is_err(),
                "invalid gas case {index} was accepted"
            );
        }
    }

    #[test]
    fn gas_emitter_round_trips_through_serde() {
        let emitter = gas_emitter(GasEmitterShape::Jet {
            origin: [0.0, 1.0, 2.0],
            direction: [0.0, 1.0, 0.0],
            radius: 0.3,
        });
        let json = serde_json::to_string(&emitter).expect("serialize gas emitter");
        let decoded: GasEmitter = serde_json::from_str(&json).expect("deserialize gas emitter");
        assert_eq!(decoded, emitter);

        for shape in [
            GasEmitterShape::Sphere {
                center: [0.0; 3],
                radius: 0.1,
            },
            GasEmitterShape::Box {
                center: [0.0; 3],
                half_extents: [0.1, 0.2, 0.3],
            },
            GasEmitterShape::Cylinder {
                center: [0.0; 3],
                radius: 0.1,
                half_height: 0.2,
            },
        ] {
            let json = serde_json::to_string(&shape).expect("serialize gas shape");
            let decoded: GasEmitterShape =
                serde_json::from_str(&json).expect("deserialize gas shape");
            assert_eq!(decoded, shape);
        }
    }
}

#[cfg(test)]
mod metered_nozzle {
    use super::*;
    #[test]
    fn constant_flow_carries_fractional_lots_across_clocks() {
        for fps in [74, 148, 296] {
            let mut d = DomainConfig {
                resolution: [88; 3],
                domain_min: [-0.055; 3],
                domain_max: [0.055; 3],
                fps: fps as f32,
                ..Default::default()
            };
            d.liquid.metered_inlet = true;
            let mut e = LiquidEmitter {
                keyframes: Vec::new(),
                id: "low".into(),
                enabled: true,
                start_frame: 0,
                end_frame: None,
                continuous: true,
                phase: None,
                particles_per_cell: 5,
                jitter: 0.6,
                initial_velocity: [0., 0., -0.3746],
                shape: LiquidEmitterShape::Jet {
                    origin: [0.; 3],
                    direction: [0., 0., -1.],
                    radius: 0.0049,
                },
            };
            let mut total = 0.;
            for i in 0..fps {
                for p in e.emit_particles(&d, i, i.into(), 5000).unwrap() {
                    total += f64::from(p.vel_vol[3]);
                }
            }
            let expected = std::f64::consts::PI * 0.0049_f64.powi(2) * 0.3746;
            eprintln!("{fps} Hz: {} mL; target {}", total * 1e6, expected * 1e6);
            assert!((total - expected).abs() < f64::from(d.voxel_size()).powi(3) / 5.);
            e.initial_velocity = [0.; 3];
            assert!(e.emit_particles(&d, 0, 0, 5000).unwrap().is_empty());
            e.continuous = false;
            assert!(!e.emit_particles(&d, 0, 0, 5000).unwrap().is_empty());
        }
    }

    fn keyed() -> (DomainConfig, LiquidEmitter) {
        let mut d = DomainConfig {
            resolution: [80, 80, 40],
            domain_min: [-1., -1., 0.],
            domain_max: [1., 1., 1.],
            fps: 24.,
            ..Default::default()
        };
        d.liquid.lip_inlet = true;
        let key = |frame: i32, yaw: f32, radius, speed| EmitterKeyframe {
            frame,
            origin: Some([0.1 * frame as f32 - 0.5, 0., 0.5]),
            direction: Some([yaw.cos(), yaw.sin(), 0.]),
            radius: Some(radius),
            speed: Some(speed),
            initial_velocity: None,
            spread: None,
            turbulence: None,
            turbulence_scale: None,
        };
        let e = LiquidEmitter {
            keyframes: vec![key(1, 0., 0.05, 6.), key(3, 1., 0.1, 12.)],
            id: "hose".into(),
            enabled: true,
            start_frame: 0,
            end_frame: None,
            continuous: true,
            phase: None,
            particles_per_cell: 8,
            jitter: 0.5,
            initial_velocity: [0.; 3],
            shape: LiquidEmitterShape::Jet {
                origin: [0.; 3],
                direction: [0., 0., 1.],
                radius: 0.02,
            },
        };
        (d, e)
    }

    #[test]
    fn a_keyed_nozzle_shears_the_plug_of_a_frame_along_its_keys() {
        let (d, e) = keyed();
        let dt = 1. / 24.;
        // The step of frame 1 covers source times 1..2: from the first key
        // to halfway to the second.
        let plug = e.emit_particles(&d, 1, 7, 1_000_000).unwrap();
        let cell = f64::from(d.voxel_size()).powi(3) / 8.;
        let expected = std::f64::consts::PI * 0.0625_f64.powi(2) * 7.5 * f64::from(dt) / cell;
        assert!(
            (plug.len() as f64 / expected - 1.).abs() < 0.02,
            "{} markers, expected {expected}",
            plug.len()
        );
        let (mut near, mut far) = (f32::MAX, 0_f32);
        for p in &plug {
            let v = [p.vel_vol[0], p.vel_vol[1], p.vel_vol[2]];
            let speed = vec_norm(v);
            assert!((5.999..=9.001).contains(&speed), "{speed}");
            // The marker that left the nozzle `a` frames ago carries the
            // state of that instant, and has travelled since.
            let a = (9. - speed) / 3.;
            (near, far) = (near.min(a), far.max(a));
            let t = 0.5 - 0.5 * a;
            let axis = normalize_or(
                [1. + (1_f32.cos() - 1.) * t, 1_f32.sin() * t, 0.],
                [1., 0., 0.],
            );
            let dir = v.map(|x| x / speed);
            assert!(vec_norm(sub(dir, axis)) < 2e-3, "{dir:?} vs {axis:?}");
            let rel = sub(
                [p.pos_mass[0], p.pos_mass[1], p.pos_mass[2]],
                [-0.3 - 0.1 * a, 0., 0.5],
            );
            let axial = rel[0] * dir[0] + rel[1] * dir[1] + rel[2] * dir[2];
            assert!((axial - speed * dt * a).abs() < 2e-3, "{axial} at {a}");
            let off = vec_norm(std::array::from_fn(|k| rel[k] - axial * dir[k]));
            assert!(off < 0.075 - 0.025 * a + 2e-3, "{off} at {a}");
        }
        assert!(near < 0.01 && far > 0.99, "{near}..{far}");
        // Past its last key the nozzle holds it.
        for p in e.emit_particles(&d, 9, 7, 1_000_000).unwrap() {
            let v = [p.vel_vol[0], p.vel_vol[1], p.vel_vol[2]];
            assert!(vec_norm(sub(v, [12. * 1_f32.cos(), 12. * 1_f32.sin(), 0.])) < 1e-3);
        }
        assert!(matches!(
            e.at(2.).shape,
            LiquidEmitterShape::Jet { radius, .. } if (radius - 0.075).abs() < 1e-6
        ));
    }

    #[test]
    fn a_keyed_jet_opens_into_a_cone_and_carries_frozen_turbulence() {
        let (d, mut e) = keyed();
        let state = |spread, turbulence: Option<(f32, f32)>| EmitterKeyframe {
            frame: 0,
            origin: Some([-0.5, 0., 0.5]),
            direction: Some([1., 0., 0.]),
            radius: Some(0.1),
            speed: Some(10.),
            initial_velocity: None,
            spread,
            turbulence: turbulence.map(|t| t.0),
            turbulence_scale: turbulence.map(|t| t.1),
        };
        // The rim leaves at the spread angle, the centre along the axis.
        e.keyframes = vec![state(Some(0.2), None)];
        let dt = 1. / 24.;
        for p in e.emit_particles(&d, 2, 7, 1_000_000).unwrap() {
            // Where it left the nozzle plane: back along its own velocity.
            let since = (p.pos_mass[0] + 0.5) / 10.;
            assert!((-1e-4..=dt + 1e-4).contains(&since), "{since}");
            for k in 1..3 {
                let left = p.pos_mass[k] - [0., 0., 0.5][k] - p.vel_vol[k] * since;
                let cone = 10. * 0.2_f32.tan() * left / 0.1;
                assert!(
                    (p.vel_vol[k] - cone).abs() < 2e-3,
                    "{} vs {cone}",
                    p.vel_vol[k]
                );
            }
            assert!((p.vel_vol[0] - 10.).abs() < 1e-4);
        }
        // Turbulence: lateral rms of the asked share of the speed, the same
        // field from one frame to the next whatever the frame's seed.
        e.keyframes = vec![state(None, Some((0.1, 0.03)))];
        let lateral = |e: &LiquidEmitter, frame, seed| {
            let plug = e.emit_particles(&d, frame, seed, 1_000_000).unwrap();
            let sum: f64 = plug
                .iter()
                .map(|p| f64::from(p.vel_vol[1]).powi(2) + f64::from(p.vel_vol[2]).powi(2))
                .sum();
            ((sum / plug.len() as f64).sqrt(), plug)
        };
        let (rms, _) = lateral(&e, 2, 7);
        assert!((rms / 1.0 - 1.).abs() < 0.2, "lateral rms {rms} m/s");
        // A marker at the lip now and one at the far end of the next plug
        // left the nozzle at the same instant: same eddy.
        e.keyframes = vec![state(None, Some((0.1, 0.2)))];
        let (rms, first) = lateral(&e, 2, 7);
        let (_, next) = lateral(&e, 3, 99);
        let mut pairs = 0;
        let mut apart = 0_f64;
        for a in first
            .iter()
            .filter(|p| p.pos_mass[0] + 0.5 < 0.01)
            .take(300)
        {
            let twin = next
                .iter()
                .filter(|p| (p.pos_mass[0] + 0.5 - 10. * dt).abs() < 0.01)
                .min_by(|p, q| {
                    let off = |m: &&GpuParticle| {
                        // Undo the lateral drift of a frame in the air.
                        let y = m.pos_mass[1] - m.vel_vol[1] * dt - a.pos_mass[1];
                        let z = m.pos_mass[2] - m.vel_vol[2] * dt - a.pos_mass[2];
                        y * y + z * z
                    };
                    off(p).total_cmp(&off(q))
                })
                .unwrap();
            apart += f64::from(
                (twin.vel_vol[1] - a.vel_vol[1]).powi(2) + (twin.vel_vol[2] - a.vel_vol[2]).powi(2),
            );
            pairs += 1;
        }
        let apart = (apart / f64::from(pairs)).sqrt();
        assert!(
            pairs > 50 && apart < 0.3 * rms,
            "{pairs} pairs differ by {apart} of {rms} m/s"
        );
    }

    #[test]
    fn nozzle_keys_are_validated() {
        let (_, good) = keyed();
        good.validate().unwrap();
        let mut both = good.clone();
        both.keyframes[1].initial_velocity = Some([1., 0., 0.]);
        let mut order = good.clone();
        order.keyframes[1].frame = 1;
        let mut ball = good.clone();
        ball.shape = LiquidEmitterShape::Sphere {
            center: [0.; 3],
            radius: 0.1,
        };
        let mut thin = good.clone();
        thin.keyframes[0].radius = Some(0.);
        for (bad, what) in [
            (both, "not both"),
            (order, "increasing"),
            (ball, "use shape Jet"),
            (thin, "keyframe.radius"),
        ] {
            let error = bad.validate().unwrap_err().to_string();
            assert!(error.contains(what), "{error}");
        }
        let json = serde_json::to_value(&good).unwrap();
        assert_eq!(json["keyframes"][1]["speed"], 12.0);
        assert!(json["keyframes"][1].get("initial_velocity").is_none());
        let mut plain = good;
        plain.keyframes.clear();
        assert!(
            serde_json::to_value(&plain)
                .unwrap()
                .get("keyframes")
                .is_none()
        );
    }

    // -- world -> local rigid emitter transform ------------------------------
    use super::tests::{assert_finite, emitter, position, test_domain, velocity};

    fn transform_30() -> DomainTransform {
        DomainTransform::from_euler_xyz(
            [0.12, -0.08, 0.05],
            [std::f32::consts::PI / 6.0, 0.0, std::f32::consts::PI / 6.0],
        )
        .unwrap()
    }

    #[test]
    fn transformed_tilted_box_emits_inside_exact_rotated_world_box() {
        let xf = transform_30();
        let min = [-0.2, -0.15, -0.1];
        let max = [0.3, 0.2, 0.12];
        let mut world = emitter(LiquidEmitterShape::Box { min, max });
        world.initial_velocity = [1.5, -0.8, 2.2];
        let local = world.transformed_to_local(&xf);
        local.validate().unwrap();
        assert!(matches!(&local.shape, LiquidEmitterShape::MeshSurface { .. }));
        let particles = local.emit_particles(&test_domain(), 3, 11, 4096).unwrap();
        assert!(!particles.is_empty());
        let expected_world_vel = world.initial_velocity;
        for particle in &particles {
            assert_finite(particle);
            let p_world = xf.point_local_to_world(position(particle));
            for axis in 0..3 {
                assert!(
                    p_world[axis] > min[axis] - 1.0e-5
                        && p_world[axis] < max[axis] + 1.0e-5,
                    "particle {p_world:?} outside rotated world box on axis {axis}"
                );
            }
            let v_world = xf.dir_local_to_world(velocity(particle));
            for axis in 0..3 {
                assert!((v_world[axis] - expected_world_vel[axis]).abs() < 1.0e-4);
            }
        }
    }

    #[test]
    fn transformed_sphere_emits_inside_exact_rotated_world_sphere() {
        let xf = transform_30();
        let center = [0.1, -0.05, 0.08];
        let radius = 0.24;
        let mut world = emitter(LiquidEmitterShape::Sphere { center, radius });
        world.initial_velocity = [-0.6, 1.1, 0.4];
        let local = world.transformed_to_local(&xf);
        local.validate().unwrap();
        let particles = local.emit_particles(&test_domain(), 0, 5, 4096).unwrap();
        assert!(!particles.is_empty());
        for particle in &particles {
            let p_world = xf.point_local_to_world(position(particle));
            let d = vec_norm(sub(p_world, center));
            assert!(d <= radius + 1.0e-5, "particle {p_world:?} outside sphere ({d})");
            let v_world = xf.dir_local_to_world(velocity(particle));
            for axis in 0..3 {
                assert!((v_world[axis] - world.initial_velocity[axis]).abs() < 1.0e-4);
            }
        }
    }

    #[test]
    fn transformed_jet_emits_inside_exact_rotated_world_jet() {
        let xf = transform_30();
        let origin = [-0.05, 0.02, -0.08];
        let direction = [0.2, 0.1, 1.0];
        let radius = 0.07;
        let mut world = emitter(LiquidEmitterShape::Jet {
            origin,
            direction,
            radius,
        });
        world.initial_velocity = [0.4, -0.3, 1.2];
        let local = world.transformed_to_local(&xf);
        local.validate().unwrap();
        let particles = local.emit_particles(&test_domain(), 0, 9, 2048).unwrap();
        assert!(!particles.is_empty());
        let axis = normalize_or(direction, [0.0, 0.0, 1.0]);
        let length = JET_STUB_RADII * radius;
        for particle in &particles {
            let p_world = xf.point_local_to_world(position(particle));
            let rel = sub(p_world, origin);
            let axial = rel[0] * axis[0] + rel[1] * axis[1] + rel[2] * axis[2];
            let radial = sub(rel, [axis[0] * axial, axis[1] * axial, axis[2] * axial]);
            assert!(
                axial >= -1.0e-5 && axial <= length + 1.0e-5,
                "jet particle axial {axial} outside [0, {length}]"
            );
            assert!(
                vec_norm(radial) <= radius + 1.0e-5,
                "jet particle radial distance outside radius"
            );
            let v_world = xf.dir_local_to_world(velocity(particle));
            for axis in 0..3 {
                assert!((v_world[axis] - world.initial_velocity[axis]).abs() < 1.0e-4);
            }
        }
    }
}
