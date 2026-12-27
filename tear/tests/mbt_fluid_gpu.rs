//! M-FLUID-GPU: a shrinkable state-machine test of `FluidSession` against a strict
//! pure-Rust reference oracle.
//!
//! The oracle owns only six facts -- `initialized`, `mode`, `frame`, `cancelled`,
//! `emitter_count`, `gas_emitter_count` and `obstacle_count` -- and every transition
//! returns the exact public error kind the session must produce (`InvalidState`,
//! `InvalidConfig`, `InvalidGeometry`, `Cancelled`). Two runs share the same model:
//!
//! * `m_fluid_lifecycle_gpu_free` executes 100 random programs of cheap lifecycle
//!   actions. A valid `step_frame`/`extract_gas_frame` would need a device, so the
//!   oracle marks it `GpuRequired` and the executor proves the session has **no**
//!   adapter before and after it: lazy initialisation holds right up to the point of
//!   the first GPU solve. A clean-subprocess probe proves the whole process stays
//!   GPU-free, down to never creating a `wgpu::Instance`.
//! * `m_fluid_gpu_state_machine` executes the same action set on a real GPU (16^3)
//!   whenever an adapter exists, running real steps, mesh and gas extraction, resets
//!   and cancellations, and verifying finite telemetry, monotonic frames and a clean
//!   reset.
//!
//! GPU uploads are lazy: `init_domain`, `add_emitter`, `add_gas_emitter`,
//! `add_obstacle`, `clear_*`, `cancel`, `reset` and `extract_mesh` before the first
//! step never create a device, so both suites exercise the same public API.

use std::sync::atomic::{AtomicUsize, Ordering};

use ba_fluid_gpu::collider::{Collider, ColliderShape};
use ba_fluid_gpu::config::{
    BRICK_DIM, BRICK_VOXELS, DomainConfig, LiquidConfig, LiquidPreset, MeshingConfig, SolverMode,
};
use ba_fluid_gpu::emitter::{GasEmitter, GasEmitterShape, LiquidEmitter, LiquidEmitterShape};
use ba_fluid_gpu::error::FluidError;
use ba_fluid_gpu::gas_solver::GasVolumeFrame;
use ba_fluid_gpu::gpu_context::{gpu_available, gpu_instance_probe_count, is_gpu_initialized};
use ba_fluid_gpu::mesher::FluidMesh;
use ba_fluid_gpu::session::{FluidSession, FrameTelemetry};
use tear_pbt::prelude::*;

const MAX_PROGRAM: u32 = 18;

// ---------------------------------------------------------------------------
// Action generator
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum Action {
    InitDomain { valid: bool, mode: u8 },
    AddEmitter(bool),
    AddGasEmitter(bool),
    AddObstacle(bool),
    ClearEmitters,
    ClearObstacles,
    StepFrame,
    ExtractMesh,
    ExtractGas,
    Reset,
    Cancel,
}

impl Action {
    fn label(&self) -> &'static str {
        match self {
            Self::InitDomain { .. } => "InitDomain",
            Self::AddEmitter(_) => "AddEmitter",
            Self::AddGasEmitter(_) => "AddGasEmitter",
            Self::AddObstacle(_) => "AddObstacle",
            Self::ClearEmitters => "ClearEmitters",
            Self::ClearObstacles => "ClearObstacles",
            Self::StepFrame => "StepFrame",
            Self::ExtractMesh => "ExtractMesh",
            Self::ExtractGas => "ExtractGas",
            Self::Reset => "Reset",
            Self::Cancel => "Cancel",
        }
    }
}

fn action_gen() -> Gen<Action> {
    r#gen::tuple((
        r#gen::u8_range(0..=10),
        r#gen::bool(),
        r#gen::u8_range(0..=2),
    ))
    .map(|(kind, valid, mode)| match kind {
        0 => Action::InitDomain { valid, mode },
        1 => Action::AddEmitter(valid),
        2 => Action::AddGasEmitter(valid),
        3 => Action::AddObstacle(valid),
        4 => Action::ClearEmitters,
        5 => Action::ClearObstacles,
        6 => Action::StepFrame,
        7 => Action::ExtractMesh,
        8 => Action::ExtractGas,
        9 => Action::Reset,
        _ => Action::Cancel,
    })
}

fn solver_mode(index: u8) -> SolverMode {
    match index % 3 {
        0 => SolverMode::Liquid,
        1 => SolverMode::Gas,
        _ => SolverMode::Coupled,
    }
}

// ---------------------------------------------------------------------------
// Strict pure-Rust reference model
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Expect {
    Ok,
    InvalidState,
    InvalidConfig,
    InvalidGeometry,
    Cancelled,
    /// A transition that is correct but would create a `wgpu` device.
    GpuRequired,
}

#[derive(Clone, Debug, Default)]
struct Model {
    initialized: bool,
    mode: Option<SolverMode>,
    frame: u32,
    cancelled: bool,
    emitter_count: usize,
    gas_emitter_count: usize,
    obstacle_count: usize,
}

impl Model {
    /// Reference transition. Returns the exact expected result and the successor
    /// state only for a successful, executed transition.
    fn transition(&self, action: &Action, gpu: bool) -> (Expect, Option<Model>) {
        let mut next = self.clone();
        let expect = match action {
            Action::InitDomain { valid, mode } => {
                if *valid {
                    next.initialized = true;
                    next.mode = Some(solver_mode(*mode));
                    next.frame = 0;
                    next.cancelled = false;
                    Expect::Ok
                } else {
                    Expect::InvalidConfig
                }
            }
            Action::AddEmitter(valid) => {
                if *valid {
                    next.emitter_count += 1;
                    Expect::Ok
                } else {
                    Expect::InvalidConfig
                }
            }
            Action::AddGasEmitter(valid) => {
                if *valid {
                    next.gas_emitter_count += 1;
                    Expect::Ok
                } else {
                    Expect::InvalidConfig
                }
            }
            Action::AddObstacle(valid) => {
                if *valid {
                    next.obstacle_count += 1;
                    Expect::Ok
                } else {
                    Expect::InvalidGeometry
                }
            }
            Action::ClearEmitters => {
                next.emitter_count = 0;
                next.gas_emitter_count = 0;
                Expect::Ok
            }
            Action::ClearObstacles => {
                next.obstacle_count = 0;
                Expect::Ok
            }
            // Cancellation is checked before the domain guard.
            Action::StepFrame if self.cancelled => Expect::Cancelled,
            Action::StepFrame if !self.initialized => Expect::InvalidState,
            Action::StepFrame => {
                if gpu {
                    next.frame += 1;
                    Expect::Ok
                } else {
                    Expect::GpuRequired
                }
            }
            Action::ExtractMesh if self.cancelled => Expect::Cancelled,
            Action::ExtractMesh if !self.initialized => Expect::InvalidState,
            Action::ExtractMesh if self.mode == Some(SolverMode::Gas) => Expect::InvalidState,
            Action::ExtractMesh => {
                // Before the first step the liquid solver does not exist, so this
                // returns an empty mesh without any device.
                Expect::Ok
            }
            Action::ExtractGas if self.cancelled => Expect::Cancelled,
            Action::ExtractGas if !self.initialized => Expect::InvalidState,
            Action::ExtractGas if self.mode == Some(SolverMode::Liquid) => Expect::InvalidState,
            Action::ExtractGas => {
                if gpu {
                    Expect::Ok
                } else {
                    Expect::GpuRequired
                }
            }
            Action::Reset if !self.initialized => Expect::InvalidState,
            Action::Reset => {
                next.frame = 0;
                next.cancelled = false;
                Expect::Ok
            }
            Action::Cancel => {
                next.cancelled = true;
                Expect::Ok
            }
        };
        let successor = (expect == Expect::Ok).then_some(next);
        (expect, successor)
    }
}

// ---------------------------------------------------------------------------
// Fixtures: valid and deliberately malformed public inputs
// ---------------------------------------------------------------------------

fn valid_domain(mode: SolverMode) -> DomainConfig {
    let liquid = LiquidConfig {
        max_particles: 20_000,
        pressure_iters: 10,
        viscosity_iters: 3,
        ..LiquidConfig::from_preset(LiquidPreset::Water)
    };
    let meshing = MeshingConfig {
        max_vertices: 200_000,
        max_triangles: 200_000,
        ..MeshingConfig::default()
    };
    DomainConfig {
        mode,
        resolution: [16, 16, 16],
        domain_min: [-0.5, -0.5, -0.5],
        domain_max: [0.5, 0.5, 0.5],
        liquid,
        meshing,
        ..DomainConfig::default()
    }
}

fn invalid_domain() -> DomainConfig {
    DomainConfig {
        resolution: [7, 16, 16],
        ..valid_domain(SolverMode::Liquid)
    }
}

fn valid_liquid_emitter() -> LiquidEmitter {
    LiquidEmitter {
        keyframes: Vec::new(),
        phase: None,
        id: "drop".into(),
        shape: LiquidEmitterShape::Sphere {
            center: [0.0, 0.0, 0.0],
            radius: 0.15,
        },
        initial_velocity: [0.0, 0.0, -1.0],
        continuous: false,
        particles_per_cell: 1,
        start_frame: 0,
        end_frame: Some(0),
        jitter: 0.2,
        enabled: true,
    }
}

fn invalid_liquid_emitter() -> LiquidEmitter {
    LiquidEmitter {
        keyframes: Vec::new(),
        shape: LiquidEmitterShape::Sphere {
            center: [f32::NAN, 0.0, 0.0],
            radius: 0.15,
        },
        ..valid_liquid_emitter()
    }
}

fn valid_gas_emitter() -> GasEmitter {
    GasEmitter {
        id: "fire".into(),
        shape: GasEmitterShape::Sphere {
            center: [0.0, 0.0, 0.0],
            radius: 0.15,
        },
        density: 1.0,
        temperature_k: 1400.0,
        fuel: 1.0,
        speed: 1.0,
        emission_rate: 2.0,
        start_frame: 0,
        end_frame: None,
        enabled: true,
    }
}

fn invalid_gas_emitter() -> GasEmitter {
    GasEmitter {
        temperature_k: 0.0,
        ..valid_gas_emitter()
    }
}

fn valid_obstacle() -> Collider {
    Collider {
        id: "floor".into(),
        shape: ColliderShape::Plane {
            normal: [0.0, 1.0, 0.0],
            offset: -0.45,
        },
        linear_velocity: [0.0; 3],
        angular_velocity: [0.0; 3],
        keyframes: Vec::new(),
        pivot: None,
        sticky: true,
        friction_override: None,
        adhesion_override: None,
        enabled: true,
    }
}

fn invalid_obstacle() -> Collider {
    Collider {
        linear_velocity: [f32::NAN, 0.0, 0.0],
        ..valid_obstacle()
    }
}

// ---------------------------------------------------------------------------
// Executor and oracle comparison
// ---------------------------------------------------------------------------

fn error_kind(error: &FluidError) -> Option<Expect> {
    match error {
        FluidError::InvalidState(_) => Some(Expect::InvalidState),
        FluidError::InvalidConfig(_) => Some(Expect::InvalidConfig),
        FluidError::InvalidGeometry(_) => Some(Expect::InvalidGeometry),
        FluidError::Cancelled => Some(Expect::Cancelled),
        _ => None,
    }
}

fn expect_result<T>(
    result: Result<T, FluidError>,
    expect: Expect,
    action: &Action,
) -> Result<(), String> {
    match result {
        Ok(_) => {
            if expect == Expect::Ok {
                Ok(())
            } else {
                Err(format!("{action:?}: expected {expect:?}, got Ok"))
            }
        }
        Err(error) => match error_kind(&error) {
            Some(actual) if actual == expect => Ok(()),
            Some(actual) => Err(format!(
                "{action:?}: expected {expect:?}, got {actual:?} ({error})"
            )),
            None => Err(format!("{action:?}: unexpected error kind: {error}")),
        },
    }
}

fn check_state(session: &FluidSession, model: &Model) -> Result<(), String> {
    if session.is_initialized() != model.initialized {
        return Err(format!(
            "initialized={} but model says {}",
            session.is_initialized(),
            model.initialized
        ));
    }
    if session.domain().map(|domain| domain.mode) != model.mode {
        return Err(format!(
            "mode={:?} but model says {:?}",
            session.domain().map(|domain| domain.mode),
            model.mode
        ));
    }
    if session.current_frame() != model.frame {
        return Err(format!(
            "frame={} but model says {}",
            session.current_frame(),
            model.frame
        ));
    }
    if session.is_cancelled() != model.cancelled {
        return Err(format!(
            "cancelled={} but model says {}",
            session.is_cancelled(),
            model.cancelled
        ));
    }
    if session.liquid_emitters().len() != model.emitter_count {
        return Err(format!(
            "liquid emitters={} but model says {}",
            session.liquid_emitters().len(),
            model.emitter_count
        ));
    }
    if session.gas_emitters().len() != model.gas_emitter_count {
        return Err(format!(
            "gas emitters={} but model says {}",
            session.gas_emitters().len(),
            model.gas_emitter_count
        ));
    }
    if session.obstacles().len() != model.obstacle_count {
        return Err(format!(
            "obstacles={} but model says {}",
            session.obstacles().len(),
            model.obstacle_count
        ));
    }
    Ok(())
}

fn verify_telemetry(telemetry: &FrameTelemetry, domain: &DomainConfig) -> Result<(), String> {
    if telemetry.frame == 0 {
        return Err("a successful step must advance the frame".into());
    }
    if !telemetry.time_s.is_finite() || telemetry.time_s < 0.0 {
        return Err(format!("non-finite time {}", telemetry.time_s));
    }
    if matches!(domain.mode, SolverMode::Liquid | SolverMode::Coupled) {
        let liquid = telemetry
            .liquid
            .as_ref()
            .ok_or("liquid telemetry missing")?;
        if !liquid.max_speed.is_finite() || !liquid.step_ms.is_finite() {
            return Err("non-finite liquid telemetry".into());
        }
        if liquid.particle_count > domain.liquid.max_particles {
            return Err(format!(
                "particle count {} exceeds {}",
                liquid.particle_count, domain.liquid.max_particles
            ));
        }
    }
    if matches!(domain.mode, SolverMode::Gas | SolverMode::Coupled) {
        let gas = telemetry.gas.as_ref().ok_or("gas telemetry missing")?;
        if !gas.max_temp_k.is_finite() || !gas.step_ms.is_finite() {
            return Err("non-finite gas telemetry".into());
        }
    }
    Ok(())
}

/// Verifies one extracted surface against the domain that produced it.
///
/// Marching Cubes can only place a vertex inside the cell lattice it samples, so a
/// position outside the domain (plus one smoothing cell of slack) means the mesher
/// read the wrong grid, and a normal that is not unit length breaks every shading
/// and collision consumer downstream.
fn verify_mesh(mesh: &FluidMesh, domain: &DomainConfig) -> Result<(), String> {
    if mesh.normals.len() != mesh.positions.len() || mesh.velocities.len() != mesh.positions.len() {
        return Err("mesh parallel arrays disagree".into());
    }
    if !mesh.indices.len().is_multiple_of(3) {
        return Err("mesh indices are not a triangle list".into());
    }
    if mesh.positions.len() > domain.meshing.max_vertices as usize {
        return Err(format!(
            "mesh holds {} vertices, above the {} cap",
            mesh.positions.len(),
            domain.meshing.max_vertices
        ));
    }
    if mesh.triangle_count() > domain.meshing.max_triangles as usize {
        return Err(format!(
            "mesh holds {} triangles, above the {} cap",
            mesh.triangle_count(),
            domain.meshing.max_triangles
        ));
    }
    let slack = 2.0 * domain.voxel_size();
    for position in &mesh.positions {
        if !position.iter().all(|lane| lane.is_finite()) {
            return Err(format!("non-finite mesh position {position:?}"));
        }
        for axis in 0..3 {
            if position[axis] < domain.domain_min[axis] - slack
                || position[axis] > domain.domain_max[axis] + slack
            {
                return Err(format!(
                    "mesh position {position:?} lies outside the domain on axis {axis}"
                ));
            }
        }
    }
    for normal in &mesh.normals {
        if !normal.iter().all(|lane| lane.is_finite()) {
            return Err(format!("non-finite mesh normal {normal:?}"));
        }
        let length = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
        if (length - 1.0).abs() > 1.0e-2 {
            return Err(format!(
                "mesh normal {normal:?} is not unit length ({length})"
            ));
        }
    }
    for velocity in &mesh.velocities {
        if !velocity.iter().all(|lane| lane.is_finite()) {
            return Err(format!("non-finite mesh velocity {velocity:?}"));
        }
    }
    for index in &mesh.indices {
        if *index as usize >= mesh.positions.len() {
            return Err(format!("mesh index {index} out of bounds"));
        }
    }
    Ok(())
}

/// Verifies one extracted gas volume against the domain and the frame it came from.
///
/// The volume is the only renderer/export-facing view of the gas grid, so it has to
/// describe *this* domain (`resolution`, `voxel_size`, `domain_min`) and *this* frame,
/// and every brick has to be a complete 8^3 leaf whose coordinate lies inside the grid:
/// a truncated brick or an out-of-range coordinate produces a `.vdb` that Blender
/// silently re-samples onto the wrong cells.
fn verify_volume(
    frame: &GasVolumeFrame,
    domain: &DomainConfig,
    expected_frame: u32,
) -> Result<(), String> {
    if frame.frame != expected_frame {
        return Err(format!(
            "volume frame {} but the session is at {expected_frame}",
            frame.frame
        ));
    }
    if frame.resolution != domain.resolution {
        return Err(format!(
            "volume resolution {:?} != domain {:?}",
            frame.resolution, domain.resolution
        ));
    }
    if frame.domain_min != domain.domain_min {
        return Err(format!(
            "volume origin {:?} != domain {:?}",
            frame.domain_min, domain.domain_min
        ));
    }
    if !frame.voxel_size.is_finite() || frame.voxel_size <= 0.0 {
        return Err("non-finite voxel size".into());
    }
    if (frame.voxel_size - domain.voxel_size()).abs() > domain.voxel_size() * 1.0e-6 {
        return Err(format!(
            "volume voxel size {} != domain {}",
            frame.voxel_size,
            domain.voxel_size()
        ));
    }
    if !frame.max_temp_k.is_finite() || !frame.total_density.is_finite() {
        return Err("non-finite volume totals".into());
    }
    if frame.total_density < 0.0 {
        return Err(format!("negative total density {}", frame.total_density));
    }
    let brick_voxels = BRICK_VOXELS as usize;
    for brick in &frame.active_bricks {
        for (field, values) in [
            ("density", brick.density.len()),
            ("temperature", brick.temperature.len()),
            ("flame", brick.flame.len()),
            ("velocity", brick.velocity.len()),
        ] {
            if values != brick_voxels {
                return Err(format!(
                    "brick {:?} holds {values} {field} samples, expected {brick_voxels}",
                    brick.brick_coord
                ));
            }
        }
        for axis in 0..3 {
            let first_cell = brick.brick_coord[axis].saturating_mul(BRICK_DIM);
            if first_cell >= frame.resolution[axis] {
                return Err(format!(
                    "brick {:?} starts at cell {first_cell} outside the {} resolution on axis {axis}",
                    brick.brick_coord, frame.resolution[axis]
                ));
            }
        }
        for value in brick
            .density
            .iter()
            .chain(&brick.temperature)
            .chain(&brick.flame)
        {
            if !value.is_finite() {
                return Err(format!(
                    "non-finite gas sample in brick {:?}",
                    brick.brick_coord
                ));
            }
        }
        for velocity in &brick.velocity {
            if !velocity.iter().all(|lane| lane.is_finite()) {
                return Err(format!(
                    "non-finite gas velocity in brick {:?}",
                    brick.brick_coord
                ));
            }
        }
    }
    Ok(())
}

fn execute(session: &mut FluidSession, action: &Action, expect: Expect) -> Result<(), String> {
    match action {
        Action::InitDomain { valid, mode } => {
            let config = if *valid {
                valid_domain(solver_mode(*mode))
            } else {
                invalid_domain()
            };
            expect_result(session.init_domain(config), expect, action)
        }
        Action::AddEmitter(valid) => {
            let emitter = if *valid {
                valid_liquid_emitter()
            } else {
                invalid_liquid_emitter()
            };
            expect_result(session.add_emitter(emitter), expect, action)
        }
        Action::AddGasEmitter(valid) => {
            let emitter = if *valid {
                valid_gas_emitter()
            } else {
                invalid_gas_emitter()
            };
            expect_result(session.add_gas_emitter(emitter), expect, action)
        }
        Action::AddObstacle(valid) => {
            let collider = if *valid {
                valid_obstacle()
            } else {
                invalid_obstacle()
            };
            expect_result(session.add_obstacle(collider), expect, action)
        }
        Action::ClearEmitters => {
            session.clear_emitters();
            if expect == Expect::Ok {
                Ok(())
            } else {
                Err(format!("{action:?}: expected {expect:?}"))
            }
        }
        Action::ClearObstacles => {
            session.clear_obstacles();
            if expect == Expect::Ok {
                Ok(())
            } else {
                Err(format!("{action:?}: expected {expect:?}"))
            }
        }
        Action::StepFrame => {
            if expect == Expect::GpuRequired {
                return match session.adapter_summary() {
                    None => Ok(()),
                    Some(summary) => Err(format!(
                        "StepFrame was expected to stay lazy but acquired {} ({})",
                        summary.name, summary.backend
                    )),
                };
            }
            let result = session.step_frame();
            if let Ok(telemetry) = &result {
                let domain = session
                    .domain()
                    .ok_or("step succeeded without a domain")?
                    .clone();
                verify_telemetry(telemetry, &domain)?;
                if telemetry.frame != session.current_frame() {
                    return Err(format!(
                        "telemetry frame {} disagrees with session frame {}",
                        telemetry.frame,
                        session.current_frame()
                    ));
                }
            }
            expect_result(result.map(|_| ()), expect, action)
        }
        Action::ExtractMesh => {
            let result = session.extract_mesh();
            if let Ok(mesh) = &result
                && expect == Expect::Ok
            {
                let domain = session
                    .domain()
                    .ok_or("mesh extraction succeeded without a domain")?
                    .clone();
                verify_mesh(mesh, &domain)?;
            }
            expect_result(result.map(|_| ()), expect, action)
        }
        Action::ExtractGas => {
            if expect == Expect::GpuRequired {
                return match session.adapter_summary() {
                    None => Ok(()),
                    Some(summary) => Err(format!(
                        "ExtractGas was expected to stay lazy but acquired {} ({})",
                        summary.name, summary.backend
                    )),
                };
            }
            let result = session.extract_gas_frame(1.0e-3);
            if let Ok(volume) = &result
                && expect == Expect::Ok
            {
                let domain = session
                    .domain()
                    .ok_or("gas extraction succeeded without a domain")?
                    .clone();
                verify_volume(volume, &domain, session.current_frame())?;
            }
            expect_result(result.map(|_| ()), expect, action)
        }
        Action::Reset => expect_result(session.reset(), expect, action),
        Action::Cancel => {
            session.cancel();
            if expect == Expect::Ok {
                Ok(())
            } else {
                Err(format!("{action:?}: expected {expect:?}"))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Clean-subprocess lazy-initialisation probe
// ---------------------------------------------------------------------------

fn mix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn synthetic_program(seed: u64) -> Vec<Action> {
    let mut state = seed;
    let mut program = vec![
        Action::StepFrame,
        Action::ExtractGas,
        Action::Reset,
        Action::InitDomain {
            valid: true,
            mode: (seed % 3) as u8,
        },
    ];
    for _ in 0..(MAX_PROGRAM - 4) {
        let draw = mix(&mut state);
        let action = match draw % 11 {
            0 => Action::InitDomain {
                valid: draw & 0x100 == 0,
                mode: (draw >> 9) as u8 % 3,
            },
            1 => Action::AddEmitter(draw & 0x200 == 0),
            2 => Action::AddGasEmitter(draw & 0x400 == 0),
            3 => Action::AddObstacle(draw & 0x800 == 0),
            4 => Action::ClearEmitters,
            5 => Action::ClearObstacles,
            6 => Action::StepFrame,
            7 => Action::ExtractMesh,
            8 => Action::ExtractGas,
            9 => Action::Reset,
            _ => Action::Cancel,
        };
        program.push(action);
    }
    program
}

/// Proves the process has not touched `wgpu` at all: no device exists **and** no
/// instance or adapter was ever created.
///
/// `is_gpu_initialized` only latches once a `wgpu::Device` exists, so on its own it
/// would still pass for code that builds a `wgpu::Instance` or enumerates adapters.
/// `gpu_instance_probe_count` counts those probes, so both are asserted together.
fn assert_zero_gpu(context: &str) {
    assert!(
        !is_gpu_initialized(),
        "{context}: a wgpu device was created"
    );
    assert_eq!(
        gpu_instance_probe_count(),
        0,
        "{context}: a wgpu instance or adapter was probed"
    );
}

#[test]
#[ignore = "run in a clean subprocess by m_fluid_lifecycle_gpu_free"]
fn zero_gpu_lifecycle_probe() {
    assert_zero_gpu("probe start");
    for seed in 0..32u64 {
        let mut session = FluidSession::new();
        let mut model = Model::default();
        for (index, action) in synthetic_program(seed).iter().enumerate() {
            let (expect, successor) = model.transition(action, false);
            if expect != Expect::GpuRequired {
                execute(&mut session, action, expect).unwrap_or_else(|error| {
                    panic!("probe seed {seed} step {index} {action:?}: {error}")
                });
                if let Some(next) = successor {
                    model = next;
                }
                check_state(&session, &model)
                    .unwrap_or_else(|error| panic!("probe seed {seed} step {index}: {error}"));
            }
            assert!(
                session.adapter_summary().is_none(),
                "probe seed {seed} step {index} acquired a device"
            );
            assert_zero_gpu(&format!("probe seed {seed} step {index}"));
        }
    }
    assert_zero_gpu("probe end");
}

fn assert_clean_process_probe() {
    let exe = std::env::current_exe().expect("integration test binary path");
    let status = std::process::Command::new(exe)
        .args([
            "--exact",
            "zero_gpu_lifecycle_probe",
            "--ignored",
            "--test-threads=1",
            "--nocapture",
        ])
        .status()
        .expect("spawn zero-GPU lifecycle probe");
    assert!(
        status.success(),
        "zero-GPU lifecycle probe failed with {status}"
    );
}

// ---------------------------------------------------------------------------
// Real-GPU gas volume oracle: a fire emitter fills bricks, reset() empties them
// ---------------------------------------------------------------------------

/// Proves the gas volume is a faithful, frame-accurate view of the grid: a lit fire
/// emitter must leave hot, soot-carrying 8^3 bricks behind, and `reset()` must return
/// an empty, zeroed volume at frame 0 rather than a stale snapshot of the last step.
fn verify_fire_volume_and_reset() -> Result<(), String> {
    let domain = valid_domain(SolverMode::Gas);
    let mut session = FluidSession::new();
    session
        .init_domain(domain.clone())
        .map_err(|error| error.to_string())?;
    session
        .add_gas_emitter(valid_gas_emitter())
        .map_err(|error| error.to_string())?;

    // Frames the fire gets to fill the grid before the volume is judged.
    const STEPS: u32 = 4;
    for _ in 0..STEPS {
        session.step_frame().map_err(|error| error.to_string())?;
    }

    let burning = session
        .extract_gas_frame(1.0e-3)
        .map_err(|error| error.to_string())?;
    verify_volume(&burning, &domain, STEPS)?;
    if burning.active_bricks.is_empty() {
        return Err("a continuous fire emitter left no active gas bricks after 4 steps".into());
    }
    if burning.total_density <= 0.0 {
        return Err(format!(
            "a burning fire emitter produced no soot (total density {})",
            burning.total_density
        ));
    }
    if burning.max_temp_k <= domain.gas.ambient_temp_k {
        return Err(format!(
            "fire must be hotter than the {} K ambient, got {} K",
            domain.gas.ambient_temp_k, burning.max_temp_k
        ));
    }

    session.reset().map_err(|error| error.to_string())?;
    let cleared = session
        .extract_gas_frame(1.0e-3)
        .map_err(|error| error.to_string())?;
    verify_volume(&cleared, &domain, 0)?;
    if !cleared.active_bricks.is_empty() {
        return Err(format!(
            "reset() left {} active gas bricks behind",
            cleared.active_bricks.len()
        ));
    }
    if cleared.total_density != 0.0 {
        return Err(format!(
            "reset() left a total density of {}",
            cleared.total_density
        ));
    }
    if (cleared.max_temp_k - domain.gas.ambient_temp_k).abs() > 1.0e-3 {
        return Err(format!(
            "reset() left the volume at {} K instead of the {} K ambient",
            cleared.max_temp_k, domain.gas.ambient_temp_k
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// M-FLUID-GPU-1: 100 GPU-free random programs against the reference oracle
// ---------------------------------------------------------------------------

#[tear_pbt::test(profile = "pr")]
fn m_fluid_lifecycle_gpu_free() {
    assert_clean_process_probe();
    let pending_steps = AtomicUsize::new(0);
    let executed_actions = AtomicUsize::new(0);
    property(
        r#gen::vec(action_gen(), 6..=MAX_PROGRAM as usize),
        |cx, program| {
            let mut session = FluidSession::new();
            let mut model = Model::default();
            for (index, action) in program.iter().enumerate() {
                cx.collect(action.label());
                let (expect, successor) = model.transition(action, false);
                if expect == Expect::GpuRequired {
                    pending_steps.fetch_add(1, Ordering::Relaxed);
                } else {
                    execute(&mut session, action, expect).unwrap_or_else(|error| {
                        panic!("M-FLUID-GPU-1 step {index} {action:?}: {error}")
                    });
                    executed_actions.fetch_add(1, Ordering::Relaxed);
                    if let Some(next) = successor {
                        model = next;
                    }
                }
                check_state(&session, &model).unwrap_or_else(|error| {
                    panic!("M-FLUID-GPU-1 step {index} {action:?}: {error}")
                });
                assert!(
                    session.adapter_summary().is_none(),
                    "the GPU-free lifecycle must never create a device (step {index} {action:?})"
                );
            }
        },
    )
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("M-FLUID-GPU-1")
    .title("100 GPU-free lifecycle programs match the pure-Rust reference state machine")
    .seed(0xBAF1_00E1)
    .runs(100)
    .example(vec![
        Action::StepFrame,
        Action::ExtractGas,
        Action::Reset,
        Action::InitDomain {
            valid: false,
            mode: 2,
        },
        Action::InitDomain {
            valid: true,
            mode: 0,
        },
        Action::AddEmitter(true),
        Action::AddGasEmitter(false),
        Action::AddObstacle(true),
        Action::StepFrame,
        Action::ExtractMesh,
        Action::ClearEmitters,
        Action::ClearObstacles,
        Action::Cancel,
        Action::StepFrame,
        Action::Reset,
        Action::ExtractMesh,
        Action::InitDomain {
            valid: false,
            mode: 1,
        },
        Action::Cancel,
        Action::InitDomain {
            valid: true,
            mode: 1,
        },
        Action::ExtractMesh,
        Action::StepFrame,
    ])
    .example(vec![
        Action::InitDomain {
            valid: true,
            mode: 2,
        },
        Action::InitDomain {
            valid: true,
            mode: 1,
        },
        Action::ExtractGas,
        Action::Cancel,
        Action::ExtractGas,
        Action::ExtractMesh,
        Action::Reset,
        Action::ExtractMesh,
        Action::AddEmitter(true),
        Action::Cancel,
        Action::InitDomain {
            valid: true,
            mode: 0,
        },
        Action::Cancel,
        Action::StepFrame,
        Action::Reset,
        Action::StepFrame,
        Action::ExtractMesh,
        Action::ClearEmitters,
        Action::ClearEmitters,
    ])
    .check();
    assert!(
        pending_steps.load(Ordering::Relaxed) > 0,
        "the lifecycle programs never reached a lazily deferred GPU step"
    );
    assert!(executed_actions.load(Ordering::Relaxed) > 0);
}

// ---------------------------------------------------------------------------
// M-FLUID-GPU-2: the same state machine on a real GPU
// ---------------------------------------------------------------------------

#[tear_pbt::test(profile = "pr")]
fn m_fluid_gpu_state_machine() {
    if !gpu_available() {
        eprintln!("[M-FLUID-GPU-2] no wgpu adapter; skipping the real-GPU state machine");
        return;
    }
    // One deterministic gas scene first: the random programs below only reach a gas
    // extraction by chance, and a volume oracle must also cover the empty state.
    verify_fire_volume_and_reset()
        .unwrap_or_else(|error| panic!("M-FLUID-GPU-2 gas volume oracle: {error}"));
    let steps = AtomicUsize::new(0);
    property(r#gen::vec(action_gen(), 6..=12), |cx, program| {
        let mut session = FluidSession::new();
        let mut model = Model::default();
        for (index, action) in program.iter().enumerate() {
            cx.collect(action.label());
            let (expect, successor) = model.transition(action, true);
            assert!(
                expect != Expect::GpuRequired,
                "a GPU oracle never defers a transition"
            );
            execute(&mut session, action, expect)
                .unwrap_or_else(|error| panic!("M-FLUID-GPU-2 step {index} {action:?}: {error}"));
            if let Some(next) = successor {
                model = next;
            }
            check_state(&session, &model)
                .unwrap_or_else(|error| panic!("M-FLUID-GPU-2 step {index} {action:?}: {error}"));
            if matches!(action, Action::StepFrame) && expect == Expect::Ok {
                steps.fetch_add(1, Ordering::Relaxed);
                assert!(session.adapter_summary().is_some());
                let telemetry = session
                    .last_telemetry()
                    .expect("a successful step stores telemetry");
                assert!(telemetry.time_s.is_finite());
                assert_eq!(telemetry.frame, session.current_frame());
            }
            if matches!(action, Action::Reset) && expect == Expect::Ok {
                assert_eq!(session.current_frame(), 0);
                assert!(!session.is_cancelled());
            }
        }
    })
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("M-FLUID-GPU-2")
    .title("Real-GPU lifecycle programs match the reference oracle at 16^3")
    .seed(0xBAF1_00E2)
    .runs(6)
    .example(vec![
        Action::InitDomain {
            valid: true,
            mode: 0,
        },
        Action::AddEmitter(true),
        Action::AddGasEmitter(true),
        Action::AddObstacle(true),
        Action::StepFrame,
        Action::ExtractMesh,
        Action::StepFrame,
        Action::ExtractMesh,
        Action::Cancel,
        Action::StepFrame,
        Action::ExtractMesh,
        Action::Reset,
        Action::StepFrame,
        Action::ExtractMesh,
        Action::ClearEmitters,
        Action::ClearObstacles,
        Action::StepFrame,
        Action::ExtractMesh,
    ])
    .example(vec![
        Action::InitDomain {
            valid: true,
            mode: 1,
        },
        Action::AddGasEmitter(true),
        Action::StepFrame,
        Action::ExtractGas,
        Action::StepFrame,
        Action::ExtractGas,
        Action::Reset,
        Action::ExtractGas,
        Action::InitDomain {
            valid: true,
            mode: 2,
        },
        Action::StepFrame,
        Action::ExtractMesh,
        Action::ExtractGas,
        Action::StepFrame,
        Action::ExtractMesh,
        Action::StepFrame,
        Action::ExtractGas,
        Action::Reset,
        Action::ExtractMesh,
    ])
    .check();
    assert!(steps.load(Ordering::Relaxed) > 0, "no real GPU step ran");
}
/// V2 Model-Based Test: verifies end-to-end watertightness, volume stability,
/// and coupled thin-film + shallow-water scenario sessions on the real GPU.
#[test]
fn m_fluid_v2_coupled_scenarios_and_watertightness() {
    use ba_fluid_gpu::bench_scene::{ScenarioPreset, build_scenario};

    if !gpu_available() {
        return;
    }

    for &scenario in &[
        ScenarioPreset::WallSplatRivulets,
        ScenarioPreset::LakeSplash,
        ScenarioPreset::SwampPlunge,
    ] {
        let bundle = build_scenario(scenario, [40, 40, 40], 30_000);
        let mut session = FluidSession::new();
        session.init_domain(bundle.domain).unwrap();
        for e in bundle.liquid_emitters {
            session.add_emitter(e).unwrap();
        }
        for c in bundle.colliders {
            session.add_obstacle(c).unwrap();
        }
        if let Some(tf) = bundle.thin_film {
            session.attach_thin_film(tf).unwrap();
        }
        if let Some(sw) = bundle.shallow_water {
            session.attach_shallow_water(sw).unwrap();
        }
        session.validate_scene_strict().unwrap();

        let mut last_tel = FrameTelemetry::default();
        for _ in 0..4 {
            last_tel = session.step_frame().unwrap();
        }
        let mesh = session.extract_mesh().unwrap();
        assert!(
            mesh.triangle_count() > 50,
            "scenario {} produced empty mesh",
            scenario.name()
        );
        assert_eq!(
            mesh.open_boundary_stats(),
            (0, 0),
            "scenario {} mesh must be watertight with 0 open loops",
            scenario.name()
        );
        if scenario == ScenarioPreset::WallSplatRivulets {
            assert!(last_tel.thin_film.is_some());
        } else {
            let sw = last_tel.shallow_water.expect("shallow water telemetry");
            assert!(sw.max_wave_amplitude_m > 1e-3);
            let sw_mesh = session.extract_shallow_water_mesh().unwrap().unwrap();
            assert!(sw_mesh.triangle_count() > 100);
        }
    }
}

/// Impact at rest, withdraw the leaf, then seek the sealed cache in arbitrary order.
#[tear_pbt::test(profile = "pr")]
fn m_fluid_keyed_skin_replay() {
    use ba_fluid_gpu::{
        collider::TriangleMeshData,
        sequence::{Layer, Output, Sequence},
    };
    use glam::{Quat, Vec3};
    if !gpu_available() {
        return;
    }
    property(r#gen::vec(r#gen::u32_range(4..=9), 3..=6), |_, seeks| {
        let mut s = FluidSession::new();
        let mut d = valid_domain(SolverMode::Liquid);
        d.gravity = [0.;3];
        d.fps = 60.;
        d.resolution = [32;3];
        s.init_domain(d).unwrap();
        let leaf = Collider {
            shape: ColliderShape::TriangleMesh(TriangleMeshData {
                vertices:vec![[-0.3,-0.3,0.], [0.3,-0.3,0.], [0.3,0.3,0.], [-0.3,0.3,0.]],
                triangles:vec![[0,1,2],[0,2,3]],
            }),
            keyframes: serde_json::from_value(serde_json::json!([
                {"frame":4},
                {"frame":9,"position":[0.06,0.,-0.12],"rotation":Quat::from_rotation_y(0.15).to_array()}
            ])).unwrap(),
            ..valid_obstacle()
        };
        s.add_obstacle(leaf).unwrap();
        s.add_emitter(LiquidEmitter{
            shape: LiquidEmitterShape::Sphere { center:[0.,0.,0.10],radius:0.05 },
            initial_velocity: [0.,0.,-3.],
            particles_per_cell:4,
            ..valid_liquid_emitter()
        }).unwrap();
        let mut seq = Sequence::new(&s,1,9,Output {layers:Some(vec![Layer::Wetting]),..Default::default()}).unwrap();
        let cache = tempfile::tempdir().unwrap();
        let dir = cache.path();
        let mut contact = Vec::new();
        for f in 1..=9 {
            s.step_frame().unwrap();
            seq.capture(&mut s,Layer::Wetting,f,Some(dir)).unwrap();
            let cells = s.wetting_state().unwrap();
            if f == 4 {
                contact = cells.iter().enumerate().filter_map(|(i,v)| (v[3]>0.5).then_some(i)).collect();
                prop_assert!(!contact.is_empty());
            }
            for &i in &contact {
                prop_assert!(cells[i][3] > 0.45);
            }
        }
        seq.seal(dir).unwrap();
        let replay = Sequence::open(dir).unwrap();
        for f in [9,4].into_iter().chain(seeks) {
            let film = replay.load(dir,Layer::Wetting,f).unwrap();
            prop_assert!(!film.mesh.is_empty());
            prop_assert_eq!(film.mesh.open_boundary_stats(), (0,0));
            let t = (f-4) as f32 / 5.;
            let q = Quat::from_rotation_y(-0.15*t);
            let shift = t * Vec3::new(0.06,0.,-0.12);
            for pair in film.mesh.positions.as_chunks::<2>().0 {
                let local = q * (Vec3::from(pair[1])-shift);
                prop_assert!((local.z-0.00004).abs() < 1e-5);
            }
        }
    }).runs(3).suppress_health_check(HealthCheck::TooSlow).property_id("M-FLUID-KEYED-SKIN").check();
}

/// M-FLUID-V6-REPLAY: compare out-of-order inspections of a reused solver
/// with a cold uninterrupted bake that never binds a mesher. The second
/// source changes both the pressure support and the set of 8³ surface pages.
#[tear_pbt::test(profile = "pr")]
fn m_fluid_v6_replay() {
    if !gpu_available() {
        eprintln!("[M-FLUID-V6-REPLAY] no wgpu adapter; skipping GPU history");
        return;
    }
    let _ctx = ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap();
    let mut d = valid_domain(SolverMode::Liquid);
    d.liquid.v6 = true;
    d.domain_min = [0.; 3];
    d.domain_max = [0.16; 3];
    d.fps = 120.;
    d.liquid.viscosity = 4.;
    d.liquid.viscosity_iters = 8;
    d.liquid.pressure_iters = 16;
    d.liquid.foam.enabled = false;
    d.liquid.whitewater.enabled = true;
    d.meshing.surface_scale = 2;
    let fresh = || {
        let mut s = FluidSession::new();
        s.init_domain(d.clone()).unwrap();
        for (frame, x, speed) in [(0, 0.043, 0.55), (2, 0.117, -0.55)] {
            let mut e = valid_liquid_emitter();
            e.id = format!("pulse-{frame}");
            e.shape = LiquidEmitterShape::Sphere {
                center: [x, 0.08, 0.09],
                radius: 0.026,
            };
            e.initial_velocity = [speed, 0., 0.];
            e.start_frame = frame;
            e.end_frame = Some(frame);
            e.particles_per_cell = 8;
            s.add_emitter(e).unwrap();
        }
        s
    };

    let snapshot = |s: &FluidSession| {
        let live = s.read_particles().unwrap();
        let mut hash = blake3::Hasher::new();
        for p in &live {
            for lane in [p.pos_mass, p.vel_vol, p.c0_wet, p.c1_age, p.c2_flags]
                .into_iter()
                .flatten()
            {
                hash.update(&lane.to_le_bytes());
            }
        }
        (live.len(), hash.finalize())
    };

    #[derive(Clone, Copy, Debug)]
    enum Op {
        Step,
        Inspect,
        Reset,
        Cancel,
        Reinit,
    }
    use Op::*;
    let action = r#gen::frequency([
        (5, r#gen::constant(Step)),
        (3, r#gen::constant(Inspect)),
        (1, r#gen::constant(Reset)),
        (1, r#gen::constant(Cancel)),
        (1, r#gen::constant(Reinit)),
    ]);

    let mut cold = fresh();
    let mut reference = vec![snapshot(&cold)];
    for _ in 0..10 {
        cold.step_frame().unwrap();
        reference.push(snapshot(&cold));
    }
    assert!(reference[1].0 > 0 && reference[3].0 > reference[2].0);
    drop(cold);

    // An uninterrupted inspection every frame is the surface oracle for
    // sparse page reuse after skipped frames, repeated reads and rewinds.
    // Keep the particle oracle above independent of all mesh extraction.
    let mut inspected = fresh();
    let mut surfaces = Vec::new();
    for (frame, expected) in reference.iter().enumerate().skip(1) {
        inspected.step_frame().unwrap();
        assert_eq!(
            &snapshot(&inspected),
            expected,
            "frame {frame}, before mesh extraction"
        );
        let mesh = inspected.extract_mesh().unwrap();
        assert_eq!(
            &snapshot(&inspected),
            expected,
            "frame {frame}, after mesh extraction"
        );
        surfaces.push((
            mesh.active_cells,
            mesh.vertex_count(),
            mesh.triangle_count(),
            mesh.signed_volume(),
        ));
    }
    assert!(surfaces[2].3 > 1.5 * surfaces[1].3);
    drop(inspected);

    let mut s = fresh();
    property(r#gen::vec(action, 3..=9), |cx, program| {
        // Reuse the allocation, including the previous program's surface pages.
        s.reset().unwrap();
        prop_assert_eq!(snapshot(&s), reference[0]);
        let mut frame = 0usize;
        let mut cancelled = false;
        // Even a shrunk program compares a reused solver with a cold start.
        for op in [Step]
            .into_iter()
            .chain(program)
            .chain([Reset, Inspect, Step, Inspect])
        {
            cx.collect(format!("{op:?}"));
            match op {
                Step if cancelled => {
                    prop_assert!(matches!(s.step_frame(), Err(FluidError::Cancelled)))
                }
                Inspect if cancelled => {
                    prop_assert!(matches!(s.extract_mesh(), Err(FluidError::Cancelled)))
                }
                Step => {
                    let t = s.step_frame().unwrap().liquid.unwrap();
                    frame += 1;
                    prop_assert_eq!(t.primary_speed_clamps, 0);
                    prop_assert_eq!(t.particle_count as usize, reference[frame].0);
                    prop_assert_eq!(t.whitewater_count, 0);
                }
                Inspect => {
                    let mesh = s.extract_mesh().unwrap();
                    verify_mesh(&mesh, &d).unwrap();
                    prop_assert_eq!(mesh.is_empty(), frame == 0);
                    if frame > 0 {
                        prop_assert_eq!(s.surface_scale(), 2);
                        prop_assert_eq!(mesh.open_boundary_stats(), (0, 0));
                        prop_assert!(mesh.signed_volume() > 0.);
                        prop_assert!(!mesh.vertex_overflow && !mesh.triangle_overflow);
                        let (active, vertices, triangles, volume) = surfaces[frame - 1];
                        prop_assert_eq!(mesh.active_cells, active);
                        prop_assert_eq!(mesh.vertex_count(), vertices);
                        prop_assert_eq!(mesh.triangle_count(), triangles);
                        prop_assert!((mesh.signed_volume() / volume - 1.).abs() < 1e-4);
                    }
                }
                Cancel => {
                    s.cancel();
                    cancelled = true;
                }
                Reset | Reinit => {
                    if matches!(op, Reset) {
                        s.reset().unwrap();
                    } else {
                        s.init_domain(d.clone()).unwrap();
                    }
                    frame = 0;
                    cancelled = false;
                    prop_assert!(s.last_telemetry().is_none());
                }
            }
            prop_assert_eq!(s.current_frame() as usize, frame);
            prop_assert_eq!(s.is_cancelled(), cancelled);
            prop_assert_eq!(s.liquid_emitters().len(), 2);
            prop_assert!(s.read_whitewater().unwrap().is_empty());
            prop_assert_eq!(snapshot(&s), reference[frame]);
        }
    })
    .example(vec![
        Inspect, Step, Step, Inspect, Reset, Step, Step, Step, Inspect,
    ])
    .example(vec![
        Step, Step, Cancel, Step, Inspect, Reinit, Step, Inspect,
    ])
    .example(vec![
        Step, Step, Inspect, Inspect, Reset, Step, Step, Step, Inspect,
    ])
    .runs(32)
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("M-FLUID-V6-REPLAY")
    .seed(0xBAF6_0010)
    .check();
}

// ---------------------------------------------------------------------------
// Adversarial expansion: playback topology, emitter SDF push-out, uncapped emitters
// ---------------------------------------------------------------------------

/// Write a liquid-only sequence cache with the given frames and a sealed manifest.
fn write_liquid_sequence(dir: &std::path::Path, frames: &[(u32, FluidMesh)]) {
    use ba_fluid_gpu::export::{BfluidFrame, write_bfluid_bytes};
    use ba_fluid_gpu::sequence::{Layer, Sequence};

    std::fs::create_dir_all(dir).unwrap();
    let mut samples = Vec::with_capacity(frames.len());
    for (frame, mesh) in frames {
        let bytes = write_bfluid_bytes(&BfluidFrame {
            frame: *frame,
            mesh: mesh.clone(),
            whitewater: Vec::new(),
        })
        .unwrap();
        std::fs::write(dir.join(Layer::Liquid.file(*frame)), &bytes).unwrap();
        samples.push(serde_json::json!({
            "frame": frame,
            "vertices": mesh.positions.len(),
            "triangles": mesh.triangle_count(),
            "bytes": bytes.len(),
            "blake3": blake3::hash(&bytes).to_hex().to_string(),
        }));
    }
    let start = frames.first().expect("sequence must have frames").0;
    let end = frames.last().expect("sequence must have frames").0;
    let manifest = serde_json::json!({
        "version": 9,
        "recipe": "adversarial-topology",
        "frame_start": start,
        "frame_end": end,
        "output": {
            "layers": null,
            "preroll": 0,
            "stride": 1,
            "include_velocity": true,
            "no_mesh": false,
            "sidecar": null,
        },
        "fps": 24.0,
        "resolution": [16, 16, 16],
        "domain_min": [-1.0, -1.0, -3.0],
        "domain_max": [7.0, 7.0, 1.0],
        "thin_film": null,
        "shallow_water": null,
        "look": "water",
        "auto_material": false,
        "layers": {"liquid": samples},
    });
    let sequence: Sequence = serde_json::from_value(manifest).unwrap();
    sequence.seal(dir).unwrap();
}

fn playback_mesh(positions: Vec<[f32; 3]>, normals: Vec<[f32; 3]>, indices: Vec<u32>) -> FluidMesh {
    let vcount = positions.len();
    FluidMesh {
        positions,
        normals,
        velocities: vec![[0.25, 0.0, -1.0]; vcount],
        indices,
        active_cells: vcount as u32,
        vertex_overflow: false,
        triangle_overflow: false,
        extract_ms: 0.5,
    }
}

fn flattened(vectors: &[[f32; 3]]) -> Vec<f32> {
    vectors.iter().flat_map(|v| *v).collect()
}

fn assert_fluid_point_attributes(
    engine: &ba_core::dom::NativeEngine,
    object: &str,
    vertex_count: usize,
) {
    use ba_core::dom::Kind;

    let handle = engine.find(Kind::Object, object).unwrap();
    let attributes = engine.mesh_attributes(handle).unwrap();
    for name in [
        "custom_normal",
        "velocity",
        "flow_a",
        "flow_b",
        "flow_mix",
        "ripple",
        "foam",
    ] {
        let attr = attributes
            .iter()
            .find(|attribute| attribute.name == name)
            .unwrap_or_else(|| panic!("{object} is missing {name}: {attributes:?}"));
        assert_eq!(attr.domain, "POINT", "{object} {name}: {attr:?}");
        assert_eq!(attr.len, vertex_count, "{object} {name}: {attr:?}");
    }
}

/// Seeking one object through changing vertex/loop counts, an empty interval and a
/// stale CORNER-domain `custom_normal` must never leave mismatched attributes, panic or
/// lose valid normals.
#[test]
fn m_fluid_playback_custom_normal_topology_seeks() {
    use ba_commands::native_physics_bake_ops::Kind;
    use ba_commands::native_physics_bake_ops::testing::{self, Session};
    use ba_core::dom::{MeshAttributeDomain, MeshAttributeType, MeshAttributeValues, NativeEngine};
    use serde_json::json;

    let root = tempfile::tempdir().unwrap();
    let seq_dir = root.path().join("seq");
    let frame_a = playback_mesh(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0.0, 0.0, 1.0]; 3],
        vec![0, 1, 2],
    );
    let frame_b = playback_mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        vec![[0.0, 1.0, 0.0]; 4],
        vec![0, 1, 2, 0, 2, 3],
    );
    let frame_empty = FluidMesh::default();
    let frame_c = playback_mesh(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.5, 1.5, 0.25],
            [0.0, 1.0, 0.0],
        ],
        vec![[-1.0, 0.0, 0.0]; 5],
        vec![0, 1, 4, 1, 2, 4, 2, 3, 4],
    );
    write_liquid_sequence(
        &seq_dir,
        &[
            (1, frame_a.clone()),
            (2, frame_b.clone()),
            (3, frame_empty.clone()),
            (4, frame_c.clone()),
            (5, frame_empty),
        ],
    );

    let mut session = Session::rooted(testing::factory(), root.path());
    let cube = session.engine.find(Kind::Object, "Cube").unwrap();
    let corner_count = session
        .engine
        .mesh_geometry(cube)
        .unwrap()
        .corner_verts
        .len();
    assert!(corner_count > 0);
    session
        .engine
        .mesh_attribute_set(
            cube,
            "custom_normal",
            MeshAttributeDomain::Corner,
            MeshAttributeType::FloatVector,
            MeshAttributeValues::Floats(&[-1.0, 0.0, 0.0].repeat(corner_count)),
        )
        .unwrap();
    let meshes_before = session.engine.items(Kind::Mesh).len();

    let seek = |session: &mut Session, frame: u32| {
        session
            .run(
                "fluid.load_sequence_frame",
                json!({"sequence_dir": "seq", "frame": frame, "object": "Cube"}),
            )
            .unwrap()
    };
    let check_mesh = |engine: &NativeEngine, expected: &FluidMesh| {
        let cube = engine.find(Kind::Object, "Cube").unwrap();
        let geometry = engine.mesh_geometry(cube).unwrap();
        assert_eq!(geometry.positions, expected.positions);
        assert_eq!(
            geometry.corner_verts.len(),
            expected.indices.len(),
            "triangle loops must match the frame topology"
        );
        assert_fluid_point_attributes(engine, "Cube", expected.positions.len());
        let attributes = engine.mesh_attributes(cube).unwrap();
        assert!(
            !attributes
                .iter()
                .any(|attribute| attribute.name == "custom_normal" && attribute.domain != "POINT"),
            "stale CORNER custom_normal survived: {attributes:?}"
        );
        let mesh = engine.ptr(cube, "data").unwrap().unwrap();
        let normals = engine
            .foreach_get_floats(mesh, "attributes", "custom_normal", 3)
            .unwrap();
        assert_eq!(normals, flattened(&expected.normals));
        assert_eq!(engine.value(mesh).unwrap().id_name(), "Cube");
    };

    // Frame 1 replaces the factory cube and its CORNER custom_normal cleanly.
    let result = seek(&mut session, 1);
    assert_eq!(result["vertices"], 3);
    assert_eq!(result["triangles"], 1);
    check_mesh(&session.engine, &frame_a);

    // Frame 2 changes vertex and loop counts.
    let result = seek(&mut session, 2);
    assert_eq!(result["vertices"], 4);
    assert_eq!(result["triangles"], 2);
    check_mesh(&session.engine, &frame_b);

    // Empty frame clears geometry and every stale fluid attribute.
    let result = seek(&mut session, 3);
    assert_eq!(result["vertices"], 0);
    assert_eq!(result["triangles"], 0);
    let cube = session.engine.find(Kind::Object, "Cube").unwrap();
    let geometry = session.engine.mesh_geometry(cube).unwrap();
    assert!(geometry.positions.is_empty());
    assert!(geometry.corner_verts.is_empty());
    let attributes = session.engine.mesh_attributes(cube).unwrap();
    for attribute in &attributes {
        if matches!(
            attribute.name.as_str(),
            "custom_normal" | "velocity" | "flow_a" | "flow_b" | "flow_mix" | "ripple" | "foam"
        ) {
            assert_eq!(attribute.len, 0, "empty frame kept {attribute:?}");
        }
    }

    // Populated frame after an empty one restores geometry and attributes.
    let result = seek(&mut session, 4);
    assert_eq!(result["vertices"], 5);
    assert_eq!(result["triangles"], 3);
    check_mesh(&session.engine, &frame_c);

    // A second empty frame must clear that topology too.
    seek(&mut session, 5);
    assert!(
        session
            .engine
            .mesh_geometry(session.engine.find(Kind::Object, "Cube").unwrap())
            .unwrap()
            .positions
            .is_empty()
    );
    let attributes = session.engine.mesh_attributes(cube).unwrap();
    for attribute in &attributes {
        if matches!(
            attribute.name.as_str(),
            "custom_normal" | "velocity" | "flow_a" | "flow_b" | "flow_mix" | "ripple" | "foam"
        ) {
            assert_eq!(attribute.len, 0, "second empty frame kept {attribute:?}");
        }
    }

    // Backward seek to a populated frame also works after the empty interval.
    seek(&mut session, 2);
    check_mesh(&session.engine, &frame_b);
    assert_eq!(
        session.engine.items(Kind::Mesh).len(),
        meshes_before,
        "seeking leaked mesh datablocks"
    );

    // The exact saved document preserves the final topology and normals.
    let reopened = NativeEngine::from_bytes(session.engine.exact_save()).unwrap();
    check_mesh(&reopened, &frame_b);
}

fn pushout_collider(id: &str, shape: ColliderShape) -> Collider {
    Collider {
        id: id.into(),
        shape,
        linear_velocity: [0.0; 3],
        angular_velocity: [0.0; 3],
        keyframes: Vec::new(),
        pivot: None,
        sticky: false,
        friction_override: None,
        adhesion_override: None,
        enabled: true,
    }
}

/// Emitters that overlap or lie completely inside solid colliders must push births
/// outside with finite velocities or reject them cleanly: never trap NaN particles,
/// explode past `max_speed`, or exceed the particle budget.
#[test]
fn m_fluid_emitter_collider_sdf_pushout() {
    if !gpu_available() {
        return;
    }
    let box_collider = pushout_collider(
        "box_wall",
        ColliderShape::Box {
            center: [-0.35, 0.0, 0.0],
            half_extents: [0.20, 0.30, 0.30],
        },
    );
    let sphere_collider = pushout_collider(
        "sphere_wall",
        ColliderShape::Sphere {
            center: [0.40, 0.0, 0.0],
            radius: 0.22,
        },
    );
    let mut domain = valid_domain(SolverMode::Liquid);
    domain.resolution = [32; 3];
    domain.domain_min = [-1.0; 3];
    domain.domain_max = [1.0; 3];
    domain.gravity = [0.0; 3];
    domain.max_speed = 20.0;
    domain.liquid.max_particles = 50_000;
    domain.liquid.whitewater.enabled = false;
    let dx = domain.voxel_size();

    let run = |label: &str, center: [f32; 3], radius: f32, velocity: [f32; 3]| {
        let mut session = FluidSession::new();
        session.init_domain(domain.clone()).unwrap();
        session.add_obstacle(box_collider.clone()).unwrap();
        session.add_obstacle(sphere_collider.clone()).unwrap();
        let mut emitter = valid_liquid_emitter();
        emitter.id = label.into();
        emitter.shape = LiquidEmitterShape::Sphere { center, radius };
        emitter.initial_velocity = velocity;
        emitter.continuous = false;
        emitter.start_frame = 0;
        emitter.end_frame = Some(0);
        emitter.particles_per_cell = 4;
        emitter.jitter = 0.25;
        session.add_emitter(emitter).unwrap();
        let telemetry = session
            .step_frame()
            .unwrap_or_else(|error| panic!("{label} step failed: {error}"));
        let liquid = telemetry.liquid.expect("liquid telemetry");
        assert!(liquid.particle_count <= domain.liquid.max_particles);
        assert!(liquid.max_speed.is_finite());
        assert!(
            liquid.max_speed <= domain.max_speed * 1.0001 + 1e-5,
            "{label} exploded to {} m/s",
            liquid.max_speed
        );
        let particles = session.read_particles().unwrap();
        let mut active = 0usize;
        let mut total_mass = 0.0f64;
        let mut trapped = 0usize;
        for particle in &particles {
            if particle.c2_flags[3].to_bits() & 1 == 0 {
                continue;
            }
            active += 1;
            let position = [
                particle.pos_mass[0],
                particle.pos_mass[1],
                particle.pos_mass[2],
            ];
            let speed = (particle.vel_vol[0] * particle.vel_vol[0]
                + particle.vel_vol[1] * particle.vel_vol[1]
                + particle.vel_vol[2] * particle.vel_vol[2])
                .sqrt();
            assert!(
                position.iter().all(|v| v.is_finite())
                    && particle.vel_vol[..3].iter().all(|v| v.is_finite()),
                "{label} spawned non-finite particle {position:?} / {:?}",
                &particle.vel_vol[..3]
            );
            assert!(
                particle.pos_mass[3].is_finite() && particle.pos_mass[3] > 0.0,
                "{label} spawned invalid mass {}",
                particle.pos_mass[3]
            );
            assert!(
                speed <= domain.max_speed * 1.0001 + 1e-5,
                "{label} particle speed {speed} exceeds max_speed"
            );
            let (_, box_distance) = box_collider.evaluate_sdf(position);
            let (_, sphere_distance) = sphere_collider.evaluate_sdf(position);
            if box_distance < -1e-4 * dx || sphere_distance < -1e-4 * dx {
                trapped += 1;
            }
            total_mass += f64::from(particle.pos_mass[3]);
        }
        assert_eq!(
            trapped, 0,
            "{label} trapped {trapped} particles in solid SDF"
        );
        assert!(
            total_mass.is_finite() && total_mass >= 0.0,
            "{label} produced invalid mass {total_mass}"
        );
        active
    };

    // Emitter straddling the box face, velocity pointing into the solid: most seeds
    // are projected out and every surviving particle stays outside both solids.
    let partial = run("wound_box", [-0.15, 0.0, 0.0], 0.14, [-1.0, 0.0, 0.0]);
    assert!(
        partial > 0,
        "partially buried emitter produced no survivors"
    );

    // Fully buried inside the box: particles either escape outside or are rejected.
    let buried_box = run("buried_box", [-0.35, 0.0, 0.0], 0.10, [0.0; 3]);
    assert!(
        buried_box <= domain.liquid.max_particles as usize,
        "buried box emitted more than the particle budget"
    );

    // Fully buried inside the sphere, with zero velocity so the fallback normal must
    // be finite and outward rather than leaving the seed at the sphere center.
    let buried_sphere = run("buried_sphere", [0.40, 0.0, 0.0], 0.08, [0.0; 3]);
    assert!(
        buried_sphere <= domain.liquid.max_particles as usize,
        "buried sphere emitted more than the particle budget"
    );
}

/// More than 256 simultaneous one-shot emitters must all be stored and sampled on the
/// GPU: no silent cap, no truncation, and every grid cell has a contributor nearby.
#[test]
fn m_fluid_emitter_count_above_256_has_no_cap() {
    if !gpu_available() {
        return;
    }
    let mut domain = valid_domain(SolverMode::Liquid);
    domain.resolution = [32; 3];
    domain.domain_min = [0.0; 3];
    domain.domain_max = [8.0; 3];
    domain.gravity = [0.0; 3];
    domain.fps = 60.0;
    domain.liquid.max_particles = 200_000;
    domain.liquid.whitewater.enabled = false;
    domain.max_speed = 20.0;

    let mut session = FluidSession::new();
    session.init_domain(domain.clone()).unwrap();
    let mut centers = Vec::with_capacity(512);
    for index in 0..512usize {
        let ix = index % 8;
        let iy = (index / 8) % 8;
        let iz = index / 64;
        let center = [ix as f32 + 0.5, iy as f32 + 0.5, iz as f32 + 0.5];
        centers.push(center);
        let mut emitter = valid_liquid_emitter();
        emitter.id = format!("src_{index}");
        emitter.shape = LiquidEmitterShape::Sphere {
            center,
            radius: 0.30,
        };
        emitter.initial_velocity = [0.0; 3];
        emitter.continuous = false;
        emitter.start_frame = 0;
        emitter.end_frame = Some(0);
        emitter.particles_per_cell = 1;
        emitter.jitter = 0.05;
        session
            .add_emitter(emitter)
            .unwrap_or_else(|error| panic!("emitter #{index} rejected: {error}"));
    }
    assert_eq!(session.liquid_emitters().len(), 512);
    session
        .validate_scene_strict()
        .expect("512 disjoint emitters must validate strictly");

    let telemetry = session.step_frame().expect("512-emitter GPU step failed");
    let liquid = telemetry.liquid.expect("liquid telemetry");
    assert!(
        liquid.particle_count >= 512,
        "512 emitters seeded only {} particles",
        liquid.particle_count
    );
    assert!(liquid.particle_count <= domain.liquid.max_particles);

    let particles = session.read_particles().unwrap();
    let mut live = Vec::new();
    for particle in &particles {
        if particle.c2_flags[3].to_bits() & 1 == 0 {
            continue;
        }
        let position = [
            particle.pos_mass[0],
            particle.pos_mass[1],
            particle.pos_mass[2],
        ];
        assert!(
            position.iter().all(|v| v.is_finite()),
            "non-finite particle {position:?}"
        );
        live.push(position);
    }
    assert!(live.len() >= 512);
    for probe in [0usize, 127, 255, 256, 383, 511] {
        let center = glam::Vec3::from(centers[probe]);
        let near = live
            .iter()
            .filter(|point| glam::Vec3::from(**point).distance(center) < 0.5)
            .count();
        assert!(
            near > 0,
            "emitter #{probe} at {center:?} contributed no particles"
        );
    }
    let mut represented = vec![false; 512];
    for point in &live {
        let ix = ((point[0] - 0.5).round() as isize).clamp(0, 7) as usize;
        let iy = ((point[1] - 0.5).round() as isize).clamp(0, 7) as usize;
        let iz = ((point[2] - 0.5).round() as isize).clamp(0, 7) as usize;
        let index = ix + iy * 8 + iz * 64;
        let center = glam::Vec3::from(centers[index]);
        if glam::Vec3::from(*point).distance(center) < 0.5 {
            represented[index] = true;
        }
    }
    let count = represented.iter().filter(|&&present| present).count();
    assert_eq!(
        count, 512,
        "only {count} of 512 simultaneous emitters contributed particles (silent cap or truncation)"
    );
}
