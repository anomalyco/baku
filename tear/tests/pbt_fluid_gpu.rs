//! P-FLUID-GPU: properties of the pure-Rust + standalone-WGSL fluid host layer.
//!
//! GPU properties acquire a real `wgpu` device only when an adapter exists.
//! The configuration, emitter, collider, `.bfluid` and OpenVDB
//! paths are pure host code, so they must prove the lazy-initialisation guarantee: a
//! clean process never creates a `wgpu` instance or device while validating configs,
//! seeding emitters, round-tripping frames or writing `.vdb` bytes.
//!
//! Covers:
//! - **P-FLUID-GPU-1** valid `DomainConfig`s pass strict validation and a session stores
//!   them without any GPU work; NaN/Inf bounds, inverted or zero-volume domains,
//!   out-of-range resolutions, tiny VRAM budgets and over-budget grids return
//!   `InvalidConfig` or `MemoryBudgetExceeded` and never touch the GPU.
//! - **P-FLUID-GPU-2** triangle meshes are validated strictly (finite vertices,
//!   in-range indices, non-degenerate area) and every accepted mesh yields finite,
//!   unit-length SDF normals at arbitrary query points.
//! - **P-FLUID-GPU-3** every liquid emitter shape seeds finite particles inside the
//!   domain, respects `max_to_emit` exactly, clamps velocities to `max_speed` and is
//!   bit-identical for identical `(emitter, frame, seed, max_to_emit)`.
//! - **P-FLUID-GPU-4** `.bfluid` frames round-trip losslessly through memory and disk,
//!   and arbitrary/truncated/mutated/hostile buffers are rejected without panicking.
//! - **P-FLUID-GPU-5** sparse 8^3 `GasVolumeFrame`s write a valid, deterministic
//!   OpenVDB 224 file whose complete header, grid descriptor table (density,
//!   temperature, flame, optional velocity) and grid bodies parse back, sanitize
//!   NaN/Inf voxels to the grid background, and reject malformed geometry.
//! - **P-FLUID-GPU-6** a shrunk 16^3..24^3 liquid scene on a real GPU conserves
//!   particles, keeps every position/velocity finite, does not penetrate a static
//!   wall, retains fluid on a vertical sticky wall and replays bit-identically.

use std::collections::BTreeMap;
use std::ops::RangeInclusive;
use std::sync::atomic::{AtomicUsize, Ordering};

use ba_fluid_gpu::bench_scene::vertical_wall_adhesion_probe;
use ba_fluid_gpu::collider::{Collider, ColliderShape, TriangleMeshData};
use ba_fluid_gpu::config::{
    DomainConfig, LiquidConfig, LiquidPreset, MemoryBudgetConfig, MeshingConfig, SolverMode,
};
use ba_fluid_gpu::emitter::{GasEmitter, GasEmitterShape, LiquidEmitter, LiquidEmitterShape};
use ba_fluid_gpu::error::FluidError;
use ba_fluid_gpu::export::{
    BFLUID_HEADER_LEN, BFLUID_MAGIC, BFLUID_VERSION, BfluidFrame, read_bfluid_bytes,
    read_bfluid_file, validate_mesh, write_bfluid_bytes, write_bfluid_file,
};
use ba_fluid_gpu::gas_solver::{GasBrickData, GasVolumeFrame};
use ba_fluid_gpu::gpu_context::{gpu_available, gpu_instance_probe_count, is_gpu_initialized};
use ba_fluid_gpu::mesher::FluidMesh;
use ba_fluid_gpu::session::FluidSession;
use ba_fluid_gpu::types::{GpuParticle, GpuWhitewater};
use ba_fluid_gpu::vdb_writer::write_vdb_bytes;
use tear_pbt::prelude::*;

/// One mebibyte, the unit of every VRAM guardrail in `MemoryBudgetConfig`.
const MIB: u64 = 1 << 20;
/// OpenVDB file-format version this writer emits.
const VDB_VERSION: u32 = 224;
/// Offset of the 36-byte ASCII UUID inside a `.vdb` header (after 21 fixed bytes).
const VDB_UUID_START: usize = 21;
/// Length of the OpenVDB ASCII UUID in bytes.
const VDB_UUID_LEN: usize = 36;

fn f32_in(range: RangeInclusive<f32>) -> Gen<f32> {
    r#gen::f64_range(f64::from(*range.start())..=f64::from(*range.end())).map(|v| v as f32)
}

fn valid_domain(res: u32, mode: SolverMode) -> DomainConfig {
    let liquid = LiquidConfig {
        max_particles: 20_000,
        ..LiquidConfig::from_preset(LiquidPreset::Water)
    };
    let meshing = MeshingConfig {
        max_vertices: 200_000,
        max_triangles: 200_000,
        ..MeshingConfig::default()
    };
    DomainConfig {
        mode,
        resolution: [res; 3],
        domain_min: [-1.0; 3],
        domain_max: [1.0; 3],
        liquid,
        meshing,
        memory_budget: MemoryBudgetConfig {
            max_vram_bytes: 2 * 1024 * MIB,
            max_sparse_bricks: 0,
        },
        ..DomainConfig::default()
    }
}

fn solver_mode(index: u8) -> SolverMode {
    match index % 3 {
        0 => SolverMode::Liquid,
        1 => SolverMode::Gas,
        _ => SolverMode::Coupled,
    }
}

// ---------------------------------------------------------------------------
// P-FLUID-GPU-1: config validation and VRAM guardrails
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
enum ConfigFault {
    None,
    NanGravity,
    InfBound,
    InvertedBounds,
    ZeroVolume,
    ResolutionTooSmall,
    ResolutionTooLarge,
    TinyVramBudget,
    VramBudgetExceeded,
}

#[derive(Clone, Debug)]
struct ConfigCase {
    config: DomainConfig,
    fault: ConfigFault,
    axis: usize,
}

fn config_fault() -> Gen<ConfigFault> {
    r#gen::frequency([
        (5, r#gen::constant(ConfigFault::None)),
        (1, r#gen::constant(ConfigFault::NanGravity)),
        (1, r#gen::constant(ConfigFault::InfBound)),
        (1, r#gen::constant(ConfigFault::InvertedBounds)),
        (1, r#gen::constant(ConfigFault::ZeroVolume)),
        (1, r#gen::constant(ConfigFault::ResolutionTooSmall)),
        (1, r#gen::constant(ConfigFault::ResolutionTooLarge)),
        (1, r#gen::constant(ConfigFault::TinyVramBudget)),
        (1, r#gen::constant(ConfigFault::VramBudgetExceeded)),
    ])
}

fn config_case() -> Gen<ConfigCase> {
    r#gen::tuple((
        config_fault(),
        r#gen::usize_range(0..=5),
        r#gen::u8_range(0..=2),
        r#gen::i32_range(-200..=200),
        r#gen::u8_range(0..=7),
    ))
    .map(|(fault, res_index, mode, wind_hundredths, axis)| {
        let resolutions = [8usize, 16, 24, 32, 64, 128];
        let res = resolutions[res_index] as u32;
        let mut config = valid_domain(res, solver_mode(mode));
        config.wind[0] = wind_hundredths as f32 * 0.01;
        config.vortex_strength = wind_hundredths as f32 * 0.005;
        config.seed = 0xBA5E_F100_D00D ^ u64::from(wind_hundredths as u8);
        let axis = usize::from(axis % 3);
        match fault {
            ConfigFault::None => {}
            ConfigFault::NanGravity => config.gravity[axis] = f32::NAN,
            ConfigFault::InfBound => config.domain_max[axis] = f32::INFINITY,
            ConfigFault::InvertedBounds => {
                config.domain_min[axis] = 1.0;
                config.domain_max[axis] = -1.0;
            }
            ConfigFault::ZeroVolume => config.domain_max[axis] = config.domain_min[axis],
            ConfigFault::ResolutionTooSmall => {
                config.resolution[axis] = if axis == 0 { 0 } else { 7 };
            }
            ConfigFault::ResolutionTooLarge => config.resolution[axis] = 513,
            ConfigFault::TinyVramBudget => {
                config.memory_budget.max_vram_bytes = 1 + (wind_hundredths.unsigned_abs() as u64);
            }
            ConfigFault::VramBudgetExceeded => {
                config.mode = SolverMode::Liquid;
                config.resolution = [64, 64, 64];
                config.memory_budget.max_vram_bytes = 16 * MIB;
            }
        }
        ConfigCase {
            config,
            fault,
            axis,
        }
    })
}

fn fault_is_matched(err: &FluidError, fault: ConfigFault) -> bool {
    match fault {
        ConfigFault::None => false,
        ConfigFault::VramBudgetExceeded => {
            matches!(err, FluidError::MemoryBudgetExceeded { .. })
        }
        ConfigFault::NanGravity
        | ConfigFault::InfBound
        | ConfigFault::InvertedBounds
        | ConfigFault::ZeroVolume
        | ConfigFault::ResolutionTooSmall
        | ConfigFault::ResolutionTooLarge
        | ConfigFault::TinyVramBudget => matches!(err, FluidError::InvalidConfig(_)),
    }
}

fn valid_liquid_emitter() -> LiquidEmitter {
    LiquidEmitter {
        keyframes: Vec::new(),
        phase: None,
        id: "probe-drop".into(),
        shape: LiquidEmitterShape::Sphere {
            center: [0.0, 0.0, 0.0],
            radius: 0.2,
        },
        initial_velocity: [0.0, 0.0, -1.0],
        continuous: false,
        particles_per_cell: 1,
        start_frame: 0,
        end_frame: Some(0),
        jitter: 0.25,
        enabled: true,
    }
}

fn valid_gas_emitter() -> GasEmitter {
    GasEmitter {
        id: "probe-fire".into(),
        shape: GasEmitterShape::Sphere {
            center: [0.0, 0.0, 0.0],
            radius: 0.2,
        },
        density: 1.0,
        temperature_k: 1200.0,
        fuel: 1.0,
        speed: 1.0,
        emission_rate: 1.0,
        start_frame: 0,
        end_frame: None,
        enabled: true,
    }
}

fn valid_obstacle() -> Collider {
    Collider {
        id: "probe-plane".into(),
        shape: ColliderShape::Plane {
            normal: [0.0, 1.0, 0.0],
            offset: -0.9,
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

/// Proves the process has not touched `wgpu` at all: no device exists **and** no
/// instance or adapter was ever created.
///
/// `is_gpu_initialized` only latches after a `wgpu::Device` exists, so on its own it
/// would still pass for code that allocates a `wgpu::Instance`, enumerates adapters or
/// probes a driver. `gpu_instance_probe_count` counts exactly those probes, so both
/// counters are asserted together.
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

/// A clean-subprocess probe. It runs a deterministic corpus of every GPU-free path and
/// proves the process never even creates a `wgpu::Instance`; the properties invoke it as
/// child process so a concurrently running GPU property cannot pollute the observation.
#[test]
#[ignore = "run in a clean subprocess by the lazy-initialisation properties"]
fn zero_gpu_purity_probe() {
    assert_zero_gpu("probe start");
    for i in 0..64u64 {
        let mode = solver_mode(i as u8);
        let config = valid_domain(16, mode);
        assert!(config.validate().is_ok());
        let mut session = FluidSession::new();
        session.init_domain(config).unwrap();
        session.add_emitter(valid_liquid_emitter()).unwrap();
        session.add_gas_emitter(valid_gas_emitter()).unwrap();
        session.add_obstacle(valid_obstacle()).unwrap();
        assert!(session.adapter_summary().is_none());
        session.reset().unwrap();
        assert!(session.adapter_summary().is_none());
        assert_zero_gpu(&format!("lifecycle iteration {i}"));
    }

    let bad = DomainConfig {
        gravity: [f32::NAN, 0.0, 0.0],
        ..valid_domain(16, SolverMode::Liquid)
    };
    assert!(bad.validate().is_err());

    let mesh = FluidMesh {
        positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        normals: vec![[0.0, 0.0, 1.0]; 3],
        velocities: vec![[0.0; 3]; 3],
        indices: vec![0, 1, 2],
        ..FluidMesh::default()
    };
    let frame = BfluidFrame {
        frame: 1,
        mesh,
        whitewater: vec![],
    };
    let bytes = write_bfluid_bytes(&frame).unwrap();
    assert_eq!(read_bfluid_bytes(&bytes).unwrap().frame, 1);
    assert_zero_gpu("bfluid round-trip");

    assert_zero_gpu("probe end");
}

/// Runs `zero_gpu_purity_probe` in a fresh process and fails if it is not clean.
fn assert_clean_process_probe() {
    let exe = std::env::current_exe().expect("integration test binary path");
    let status = std::process::Command::new(exe)
        .args([
            "--exact",
            "zero_gpu_purity_probe",
            "--ignored",
            "--test-threads=1",
            "--nocapture",
        ])
        .status()
        .expect("spawn zero-GPU purity probe");
    assert!(
        status.success(),
        "zero-GPU purity probe failed with {status}"
    );
}

#[tear_pbt::test]
fn p_fluid_config_validation_and_vram_guardrails() {
    assert_clean_process_probe();
    property(config_case(), |cx, case| {
        cx.collect(format!("{:?}", case.fault));
        match case.fault {
            ConfigFault::None => {
                prop_assert!(
                    case.config.validate().is_ok(),
                    "valid config was rejected: {:?}",
                    case.config.validate()
                );
                let cells = case
                    .config
                    .total_cells()
                    .expect("valid resolution product must not overflow");
                let expected = u64::from(case.config.resolution[0])
                    * u64::from(case.config.resolution[1])
                    * u64::from(case.config.resolution[2]);
                prop_assert_eq!(cells, expected);
                prop_assert!(
                    case.config.estimate_vram_bytes() <= case.config.memory_budget.max_vram_bytes,
                    "valid config must fit its own budget"
                );
                prop_assert!(matches!(
                    case.config.mode,
                    SolverMode::Liquid | SolverMode::Gas | SolverMode::Coupled
                ));
                prop_assert!(case.config.voxel_size().is_finite());
                prop_assert!(case.config.voxel_size() > 0.0);
                prop_assert!(case.config.frame_dt().is_finite());
            }
            fault => {
                let err = case
                    .config
                    .validate()
                    .err()
                    .unwrap_or_else(|| panic!("{fault:?} config unexpectedly validated"));
                prop_assert!(
                    fault_is_matched(&err, fault),
                    "{fault:?} produced the wrong error: {err}"
                );
            }
        }

        // The session must mirror validation and never acquire a GPU context.
        let mut session = FluidSession::new();
        let initialized = session.init_domain(case.config.clone());
        if matches!(case.fault, ConfigFault::None) {
            prop_assert!(initialized.is_ok());
            prop_assert!(session.is_initialized());
            prop_assert!(!session.is_cancelled());
            prop_assert_eq!(session.current_frame(), 0);
            prop_assert!(session.last_telemetry().is_none());
            let stored = session.domain().expect("stored domain");
            prop_assert_eq!(stored.mode, case.config.mode);
            prop_assert_eq!(stored.resolution, case.config.resolution);
            prop_assert_eq!(session.liquid_emitters().len(), 0);
            session.add_emitter(valid_liquid_emitter()).unwrap();
            session.add_gas_emitter(valid_gas_emitter()).unwrap();
            session.add_obstacle(valid_obstacle()).unwrap();
            prop_assert_eq!(session.liquid_emitters().len(), 1);
            prop_assert_eq!(session.gas_emitters().len(), 1);
            prop_assert_eq!(session.obstacles().len(), 1);
            prop_assert!(session.reset().is_ok());
            prop_assert_eq!(session.current_frame(), 0);
            prop_assert!(!session.is_cancelled());
        } else {
            let err = initialized.expect_err("invalid config must be rejected");
            prop_assert!(
                fault_is_matched(&err, case.fault),
                "session init produced the wrong error: {err}"
            );
            prop_assert!(!session.is_initialized());
            prop_assert!(session.domain().is_none());
            prop_assert_eq!(session.current_frame(), 0);
        }
        prop_assert!(
            session.adapter_summary().is_none(),
            "GPU-free configuration work must not create a device (axis {})",
            case.axis
        );
    })
    .property_id("P-FLUID-GPU-1")
    .title("Domain configuration validation and VRAM guardrails stay on the CPU")
    .seed(0xBAF1_00D1)
    .check();
}

// ---------------------------------------------------------------------------
// P-FLUID-GPU-2: malformed mesh & collider rejection
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
enum MeshFault {
    None,
    NanVertex,
    InfVertex,
    OutOfBoundsIndex,
    Empty,
    Degenerate,
    RepeatedIndex,
}

#[derive(Clone, Debug)]
struct MeshCase {
    fault: MeshFault,
    offset: [f32; 3],
    scale: f32,
}

fn mesh_fault() -> Gen<MeshFault> {
    r#gen::frequency([
        (4, r#gen::constant(MeshFault::None)),
        (1, r#gen::constant(MeshFault::NanVertex)),
        (1, r#gen::constant(MeshFault::InfVertex)),
        (1, r#gen::constant(MeshFault::OutOfBoundsIndex)),
        (1, r#gen::constant(MeshFault::Empty)),
        (1, r#gen::constant(MeshFault::Degenerate)),
        (1, r#gen::constant(MeshFault::RepeatedIndex)),
    ])
}

fn mesh_case() -> Gen<MeshCase> {
    r#gen::tuple((
        mesh_fault(),
        f32_in(-2.0..=2.0),
        f32_in(-2.0..=2.0),
        f32_in(-2.0..=2.0),
        f32_in(0.1..=3.0),
    ))
    .map(|(fault, x, y, z, scale)| MeshCase {
        fault,
        offset: [x, y, z],
        scale,
    })
}

/// Eight cube corners and twelve consistently wound triangles: every triangle is
/// non-degenerate whatever the positive scale and translation.
fn cube_mesh(offset: [f32; 3], scale: f32) -> TriangleMeshData {
    let corners = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ];
    let vertices = corners
        .iter()
        .map(|corner| {
            [
                offset[0] + corner[0] * scale,
                offset[1] + corner[1] * scale,
                offset[2] + corner[2] * scale,
            ]
        })
        .collect();
    let triangles = vec![
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [1, 2, 6],
        [1, 6, 5],
        [2, 3, 7],
        [2, 7, 6],
        [3, 0, 4],
        [3, 4, 7],
    ];
    TriangleMeshData {
        vertices,
        triangles,
    }
}

impl MeshCase {
    fn mesh(&self) -> TriangleMeshData {
        let mut mesh = cube_mesh(self.offset, self.scale);
        match self.fault {
            MeshFault::None => {}
            MeshFault::NanVertex => mesh.vertices[0][0] = f32::NAN,
            MeshFault::InfVertex => mesh.vertices[0][1] = f32::INFINITY,
            MeshFault::OutOfBoundsIndex => {
                mesh.triangles[0][0] = mesh.vertices.len() as u32;
            }
            MeshFault::Empty => {
                mesh.vertices.clear();
                mesh.triangles.clear();
            }
            MeshFault::Degenerate => {
                mesh.vertices.fill(self.offset);
            }
            MeshFault::RepeatedIndex => {
                mesh.triangles = vec![[0, 0, 1]; 12];
            }
        }
        mesh
    }

    fn probe_points(&self) -> [[f32; 3]; 5] {
        let [x, y, z] = self.offset;
        let s = self.scale * 0.5;
        [
            [x, y, z],
            [x + s, y, z],
            [x - s, y, z],
            [x, y + s, z],
            [x, y, z + s],
        ]
    }
}

#[tear_pbt::test]
fn p_fluid_malformed_mesh_and_collider_rejection() {
    property(mesh_case(), |cx, case| {
        cx.collect(format!("{:?}", case.fault));
        let mesh = case.mesh();
        let shape = LiquidEmitterShape::MeshSurface {
            vertices: mesh.vertices.clone(),
            triangles: mesh.triangles.clone(),
        };
        let collider = Collider {
            id: "generated-mesh".into(),
            shape: ColliderShape::TriangleMesh(mesh.clone()),
            linear_velocity: [0.0; 3],
            angular_velocity: [0.0; 3],
            keyframes: Vec::new(),
            pivot: None,
            sticky: false,
            friction_override: None,
            adhesion_override: None,
            enabled: true,
        };

        if matches!(case.fault, MeshFault::None) {
            prop_assert!(mesh.validate().is_ok());
            prop_assert!(collider.validate().is_ok());
            prop_assert!(shape.validate().is_ok());
            prop_assert_eq!(mesh.triangles.len(), 12);
            for point in case.probe_points() {
                let (normal, distance) = collider.evaluate_sdf(point);
                prop_assert!(
                    normal.iter().all(|lane| lane.is_finite()),
                    "non-finite SDF normal {normal:?} at {point:?}"
                );
                prop_assert!(
                    distance.is_finite(),
                    "non-finite SDF distance {distance} at {point:?}"
                );
                let length =
                    (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
                prop_assert!(
                    (length - 1.0).abs() < 1.0e-3,
                    "SDF normal {normal:?} is not unit length ({length})"
                );
            }
        } else {
            prop_assert!(matches!(
                mesh.validate(),
                Err(FluidError::InvalidGeometry(_))
            ));
            prop_assert!(matches!(
                collider.validate(),
                Err(FluidError::InvalidGeometry(_))
            ));
            prop_assert!(matches!(
                shape.validate(),
                Err(FluidError::InvalidGeometry(_))
            ));
        }
    })
    .property_id("P-FLUID-GPU-2")
    .title("Triangle meshes are validated strictly and accepted meshes give finite SDF normals")
    .seed(0xBAF1_00D2)
    .check();
}

// ---------------------------------------------------------------------------
// P-FLUID-GPU-3: emitter conservation and determinism
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct EmitterCase {
    shape_index: u8,
    a: f32,
    b: f32,
    seed: u64,
    max_to_emit: usize,
    particles_per_cell: u32,
    jitter: f32,
    continuous: bool,
    start_frame: u32,
    frame: u32,
    end_frame: Option<u32>,
    velocity: [f32; 3],
    max_speed: f32,
}

fn emitter_case() -> Gen<EmitterCase> {
    r#gen::tuple((
        r#gen::tuple((
            r#gen::u8_range(0..=6),
            f32_in(0.0..=1.0),
            f32_in(0.0..=1.0),
            r#gen::u64_range(0..=u64::MAX),
            r#gen::usize_range(0..=2_000),
            r#gen::u32_range(1..=4),
            f32_in(0.0..=1.0),
            // Far below every shape's natural seed speed, so the emitter speed
            // clamp in `emit_particles` is genuinely exercised.
            f32_in(0.2..=2.5),
        )),
        r#gen::tuple((
            r#gen::bool(),
            r#gen::u32_range(0..=4),
            r#gen::u32_range(0..=8),
            f32_in(-0.5..=0.5),
            f32_in(-0.5..=0.5),
            r#gen::bool(),
        )),
    ))
    .map(
        |(
            (shape_index, a, b, seed, max_to_emit, particles_per_cell, jitter, max_speed),
            (continuous, start_frame, frame, vx, vy, bounded),
        )| {
            EmitterCase {
                shape_index,
                a,
                b,
                seed,
                max_to_emit,
                particles_per_cell,
                jitter,
                continuous,
                start_frame,
                frame,
                end_frame: bounded.then_some(start_frame + 1 + (seed as u32 % 4)),
                velocity: [vx, vy, 0.0],
                max_speed,
            }
        },
    )
}

impl EmitterCase {
    fn shape(&self) -> LiquidEmitterShape {
        let a = self.a;
        let b = self.b;
        match self.shape_index {
            0 => LiquidEmitterShape::Sphere {
                center: [0.0, 0.0, 0.0],
                radius: 0.05 + 0.35 * a,
            },
            1 => {
                let half = 0.05 + 0.4 * a;
                LiquidEmitterShape::Box {
                    min: [-half, -half, -half],
                    max: [half, half, half],
                }
            }
            2 => LiquidEmitterShape::Cylinder {
                center: [0.0, 0.0, 0.0],
                radius: 0.05 + 0.3 * a,
                height: 0.2 + 0.5 * b,
            },
            3 => LiquidEmitterShape::Jet {
                origin: [0.0, 0.0, -0.35],
                direction: [a - 0.5, b - 0.5, 1.0],
                radius: 0.05 + 0.2 * a,
            },
            4 => {
                let major = 0.15 + 0.15 * a;
                LiquidEmitterShape::CrownRing {
                    center: [0.0, 0.0, -0.2],
                    major_radius: major,
                    tube_radius: 0.02 + 0.05 * a.min(0.8),
                    outward_speed: 1.0 + 2.0 * b,
                    upward_speed: 0.5 + 1.5 * a,
                }
            }
            5 => LiquidEmitterShape::WallSplat {
                origin: [-0.45, 0.0, 0.0],
                target_normal: [1.0, a - 0.5, b - 0.5],
                radius: 0.05 + 0.25 * a,
                speed: 0.5 + 3.0 * b,
                spread_angle_rad: 0.1 + 1.2 * a,
            },
            _ => LiquidEmitterShape::MeshSurface {
                vertices: vec![
                    [-0.3, -0.3, -0.1 + 0.2 * a],
                    [0.3, -0.3, -0.1 + 0.2 * b],
                    [0.3, 0.3, -0.1],
                    [-0.3, 0.3, 0.1],
                ],
                triangles: vec![[0, 1, 2], [0, 2, 3]],
            },
        }
    }

    fn emitter(&self) -> LiquidEmitter {
        LiquidEmitter {
            keyframes: Vec::new(),
            phase: None,
            id: format!("emitter-{}", self.shape_index),
            shape: self.shape(),
            initial_velocity: self.velocity,
            continuous: self.continuous,
            particles_per_cell: self.particles_per_cell,
            start_frame: self.start_frame,
            end_frame: self.end_frame,
            jitter: self.jitter,
            enabled: true,
        }
    }
}

fn emitter_domain() -> DomainConfig {
    let liquid = LiquidConfig {
        max_particles: 50_000,
        ..LiquidConfig::from_preset(LiquidPreset::Water)
    };
    let mut domain = valid_domain(32, SolverMode::Liquid);
    domain.domain_min = [-0.5; 3];
    domain.domain_max = [0.5; 3];
    domain.max_speed = 20.0;
    domain.liquid = liquid;
    domain
}

fn particle_bits(particle: &GpuParticle) -> [u32; 20] {
    let mut bits = [0u32; 20];
    for (lane_index, lane) in [
        particle.pos_mass,
        particle.vel_vol,
        particle.c0_wet,
        particle.c1_age,
        particle.c2_flags,
    ]
    .iter()
    .enumerate()
    {
        for (component, value) in lane.iter().enumerate() {
            bits[lane_index * 4 + component] = value.to_bits();
        }
    }
    bits
}

/// Mean world-Z of the particles whose c2_flags bit 0 marks them active.
///
/// Returns (active_count, mean_z); inactive slots left over from the emitter
/// budget keep their default zero position and must not dilute the statistic.
fn active_mean_z(particles: &[GpuParticle]) -> (usize, f64) {
    let mut active = 0usize;
    let mut sum = 0.0f64;
    for particle in particles {
        if particle.c2_flags[3].to_bits() & 1 == 1 {
            active += 1;
            sum += f64::from(particle.pos_mass[2]);
        }
    }
    let mean = if active == 0 {
        0.0
    } else {
        sum / active as f64
    };
    (active, mean)
}

/// Live (bit-0 active) particle count and total mass, summed over `pos_mass.w`.
///
/// The uploaded buffer keeps every allocated slot: an unused slot keeps its default
/// zero position and zero mass, so neither a raw `len()` nor a telemetry count of
/// allocated slots says anything about how much fluid is actually alive.
fn live_population(particles: &[GpuParticle]) -> (usize, f64) {
    let mut live = 0usize;
    let mut mass = 0.0f64;
    for particle in particles {
        if particle.c2_flags[3].to_bits() & 1 == 1 {
            live += 1;
            mass += f64::from(particle.pos_mass[3]);
        }
    }
    (live, mass)
}

#[tear_pbt::test]
fn p_fluid_emitter_conservation_and_determinism() {
    property(emitter_case(), |cx, case| {
        let mut domain = emitter_domain();
        // A per-case cap inside [0.2, 2.5] m/s, below every shape's natural
        // seed speed, so the clamp branch in emit_particles is truly reached.
        domain.max_speed = case.max_speed;
        let emitter = case.emitter();
        prop_assert!(emitter.validate().is_ok());
        cx.collect(format!("shape{}", case.shape_index));
        cx.collect(format!("max_speed{:.1}", case.max_speed));

        let particles = emitter
            .emit_particles(&domain, case.frame, case.seed, case.max_to_emit)
            .expect("validated emitter must seed");

        // `max_to_emit` is a hard bound, including the zero budget.
        prop_assert!(
            particles.len() <= case.max_to_emit,
            "emitted {} particles for a budget of {}",
            particles.len(),
            case.max_to_emit
        );
        if case.max_to_emit == 0 || !emitter.is_active(case.frame) {
            prop_assert!(particles.is_empty());
        }

        for particle in &particles {
            for axis in 0..3 {
                let position = particle.pos_mass[axis];
                prop_assert!(
                    position.is_finite(),
                    "non-finite position lane {axis}: {position}"
                );
                prop_assert!(position >= domain.domain_min[axis] - 1.0e-6);
                prop_assert!(position <= domain.domain_max[axis] + 1.0e-6);
                prop_assert!(particle.vel_vol[axis].is_finite());
            }
            let speed = (particle.vel_vol[0] * particle.vel_vol[0]
                + particle.vel_vol[1] * particle.vel_vol[1]
                + particle.vel_vol[2] * particle.vel_vol[2])
                .sqrt();
            prop_assert!(
                speed <= domain.max_speed * 1.0001 + 1.0e-6,
                "seed velocity {speed} exceeds max_speed {}",
                domain.max_speed
            );
            prop_assert!(particle.pos_mass[3].is_finite() && particle.pos_mass[3] > 0.0);
            prop_assert_eq!(particle.c2_flags[3].to_bits() & 1, 1);
            prop_assert!(particle.c0_wet.iter().all(|lane| lane.is_finite()));
            prop_assert!(particle.c1_age.iter().all(|lane| lane.is_finite()));
        }

        // Exact replay for the same emitter, frame, seed and budget.
        let replay = emitter
            .emit_particles(&domain, case.frame, case.seed, case.max_to_emit)
            .expect("replay must seed");
        prop_assert_eq!(replay.len(), particles.len());
        for (index, (a, b)) in particles.iter().zip(&replay).enumerate() {
            prop_assert!(
                particle_bits(a) == particle_bits(b),
                "particle {} differs on replay",
                index
            );
        }

        // A shape that overfills the domain hits the budget exactly.
        let giant = LiquidEmitter {
            keyframes: Vec::new(),
            phase: None,
            id: "giant".into(),
            shape: LiquidEmitterShape::Sphere {
                center: [0.0, 0.0, 0.0],
                radius: 0.45,
            },
            initial_velocity: [0.0; 3],
            continuous: true,
            particles_per_cell: case.particles_per_cell,
            start_frame: 0,
            end_frame: None,
            jitter: case.jitter,
            enabled: true,
        };
        let bound = 1 + (case.seed % 400) as usize;
        let filled = giant
            .emit_particles(&domain, 0, case.seed, bound)
            .expect("giant sphere must seed");
        prop_assert!(
            !filled.is_empty() && filled.len() <= bound,
            "max_to_emit bound violated: {} > {bound}",
            filled.len()
        );
        let single = giant
            .emit_particles(&domain, 0, case.seed, 1)
            .expect("giant sphere must seed one particle");
        prop_assert!(
            single.len() == 1,
            "a budget of one yields exactly one particle, got {}",
            single.len()
        );
    })
    .property_id("P-FLUID-GPU-3")
    .title("Liquid emitters are bounded, in-domain, finite and bit-deterministic")
    .seed(0xBAF1_00D3)
    .check();
}

// ---------------------------------------------------------------------------
// P-FLUID-GPU-4: .bfluid round-trip and hostile-buffer rejection
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
enum Mutation {
    Truncate,
    Append,
    Magic,
    Version,
    IndexCount,
    VertexCount,
    NanFloat,
    BadKind,
    HugeCounts,
}

fn mutation_gen() -> Gen<Mutation> {
    r#gen::frequency([
        (2, r#gen::constant(Mutation::Truncate)),
        (1, r#gen::constant(Mutation::Append)),
        (1, r#gen::constant(Mutation::Magic)),
        (1, r#gen::constant(Mutation::Version)),
        (1, r#gen::constant(Mutation::IndexCount)),
        (1, r#gen::constant(Mutation::VertexCount)),
        (1, r#gen::constant(Mutation::NanFloat)),
        (1, r#gen::constant(Mutation::BadKind)),
        (1, r#gen::constant(Mutation::HugeCounts)),
    ])
}

#[derive(Clone, Debug)]
struct BfluidCase {
    frame: u32,
    positions: Vec<[f32; 3]>,
    triangles: Vec<[u32; 3]>,
    whitewater: Vec<GpuWhitewater>,
    mutation: Mutation,
    cut: usize,
    junk: Vec<u8>,
}

fn coord3() -> Gen<[f32; 3]> {
    f32_in(-8.0..=8.0).flat_map(|x| {
        f32_in(-8.0..=8.0).flat_map(move |y| f32_in(-8.0..=8.0).map(move |z| [x, y, z]))
    })
}

fn whitewater_case() -> Gen<GpuWhitewater> {
    f32_in(-5.0..=5.0).flat_map(|x| {
        f32_in(-5.0..=5.0).flat_map(move |y| {
            f32_in(-5.0..=5.0).flat_map(move |z| {
                f32_in(0.1..=2.0).flat_map(move |life| {
                    r#gen::u8_range(0..=2).flat_map(move |kind| {
                        f32_in(0.001..=0.05).flat_map(move |radius| {
                            f32_in(0.0..=1.0).flat_map(move |foam| {
                                r#gen::constant(GpuWhitewater {
                                    pos_life: [x, y, z, life],
                                    vel_kind: [y, z, x, f32::from(kind)],
                                    meta: [radius, life, foam, 0.0],
                                })
                            })
                        })
                    })
                })
            })
        })
    })
}

fn bfluid_case() -> Gen<BfluidCase> {
    r#gen::vec(coord3(), 3..=20).flat_map(|positions| {
        let vertex_count = positions.len() as u32;
        let positions_outer = positions.clone();
        r#gen::vec(
            r#gen::vec(r#gen::u32_range(0..=vertex_count - 1), 3..=3)
                .map(|corners| [corners[0], corners[1], corners[2]]),
            1..=10,
        )
        .flat_map(move |triangles| {
            let positions = positions_outer.clone();
            let triangles = triangles.clone();
            r#gen::tuple((
                mutation_gen(),
                r#gen::usize_range(0..=16),
                r#gen::bytes_len(0..=256),
                r#gen::u32_range(0..=1_000_000),
            ))
            .flat_map(move |(mutation, cut, junk, frame)| {
                // BadKind rewrites the kind lane of the last whitewater record, so
                // it must have one. An empty vector would silently fall back to a
                // Version mutation and leave the whitewater kind check untested.
                let lengths = if matches!(mutation, Mutation::BadKind) {
                    1..=6
                } else {
                    0..=6
                };
                let positions = positions.clone();
                let triangles = triangles.clone();
                let junk = junk.clone();
                r#gen::vec(whitewater_case(), lengths).map(move |whitewater| BfluidCase {
                    frame,
                    positions: positions.clone(),
                    triangles: triangles.clone(),
                    whitewater,
                    mutation,
                    cut,
                    junk: junk.clone(),
                })
            })
        })
    })
}

fn normalized(value: [f32; 3]) -> [f32; 3] {
    let length = (value[0] * value[0] + value[1] * value[1] + value[2] * value[2]).sqrt();
    if length.is_finite() && length > 1.0e-6 {
        [value[0] / length, value[1] / length, value[2] / length]
    } else {
        [0.0, 1.0, 0.0]
    }
}

impl BfluidCase {
    fn mesh(&self) -> FluidMesh {
        FluidMesh {
            positions: self.positions.clone(),
            normals: self.positions.iter().map(|p| normalized(*p)).collect(),
            velocities: self
                .positions
                .iter()
                .map(|p| [p[0] * 0.1, p[1] * 0.1, p[2] * 0.1])
                .collect(),
            indices: self
                .triangles
                .iter()
                .flat_map(|triangle| triangle.iter().copied())
                .collect(),
            active_cells: 7,
            vertex_overflow: false,
            triangle_overflow: false,
            extract_ms: 0.5,
        }
    }

    fn mutated(&self, bytes: &[u8]) -> Vec<u8> {
        let mut hostile = bytes.to_vec();
        match self.mutation {
            Mutation::Truncate => {
                let keep = self.cut % hostile.len();
                hostile.truncate(keep);
            }
            Mutation::Append => hostile.push(0xAB),
            Mutation::Magic => hostile[0] ^= 0xFF,
            Mutation::Version => {
                hostile[4..8].copy_from_slice(&(BFLUID_VERSION + 1).to_le_bytes());
            }
            Mutation::IndexCount => hostile[16..20].copy_from_slice(&4u32.to_le_bytes()),
            Mutation::VertexCount => hostile[12..16].copy_from_slice(&0u32.to_le_bytes()),
            Mutation::NanFloat => {
                hostile[24..28].copy_from_slice(&f32::NAN.to_bits().to_le_bytes());
            }
            Mutation::BadKind => {
                // The generator guarantees a record exists whenever this mutation
                // is drawn, so this always reaches the whitewater kind validator.
                assert!(
                    !self.whitewater.is_empty(),
                    "BadKind is generated only with a non-empty whitewater payload"
                );
                // vel_kind.w is the 8th float of the last 48-byte record.
                let kind_at = hostile.len() - 20;
                hostile[kind_at..kind_at + 4].copy_from_slice(&7.0f32.to_bits().to_le_bytes());
            }
            Mutation::HugeCounts => {
                hostile[12..16].copy_from_slice(&0x0010_0000u32.to_le_bytes());
                hostile[20..24].copy_from_slice(&0x0010_0000u32.to_le_bytes());
            }
        }
        hostile
    }
}

fn same_whitewater(a: &GpuWhitewater, b: &GpuWhitewater) -> bool {
    a.pos_life.map(f32::to_bits) == b.pos_life.map(f32::to_bits)
        && a.vel_kind.map(f32::to_bits) == b.vel_kind.map(f32::to_bits)
        && a.meta.map(f32::to_bits) == b.meta.map(f32::to_bits)
}

#[tear_pbt::test]
fn p_fluid_bfluid_roundtrip_and_fuzz_rejection() {
    property(bfluid_case(), |cx, case| {
        cx.collect(format!("{:?}", case.mutation));
        let mesh = case.mesh();
        prop_assert!(validate_mesh(&mesh).is_ok());
        let frame = BfluidFrame {
            frame: case.frame,
            mesh,
            whitewater: case.whitewater.clone(),
        };
        let bytes = write_bfluid_bytes(&frame).expect("valid frame must serialise");
        prop_assert!(bytes.len() >= BFLUID_HEADER_LEN);
        prop_assert_eq!(&bytes[..4], BFLUID_MAGIC.as_slice());
        prop_assert_eq!(
            u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
            BFLUID_VERSION
        );

        let decoded = read_bfluid_bytes(&bytes).expect("own bytes must parse");
        prop_assert_eq!(decoded.frame, frame.frame);
        prop_assert_eq!(decoded.mesh.positions.len(), frame.mesh.positions.len());
        prop_assert_eq!(decoded.mesh.indices, frame.mesh.indices);
        prop_assert_eq!(decoded.whitewater.len(), frame.whitewater.len());
        for (a, b) in decoded.mesh.positions.iter().zip(&frame.mesh.positions) {
            prop_assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
        }
        for (a, b) in decoded.mesh.normals.iter().zip(&frame.mesh.normals) {
            prop_assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
        }
        for (a, b) in decoded.mesh.velocities.iter().zip(&frame.mesh.velocities) {
            prop_assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
        }
        for (a, b) in decoded.whitewater.iter().zip(&frame.whitewater) {
            prop_assert!(same_whitewater(a, b));
        }

        let directory = tempfile::tempdir().expect("tempdir");
        let path = directory.path().join("frame.bfluid");
        let written = write_bfluid_file(&path, &frame).expect("file write");
        prop_assert_eq!(written, bytes.len());
        let from_disk = read_bfluid_file(&path).expect("file read");
        prop_assert_eq!(from_disk.frame, frame.frame);
        prop_assert_eq!(from_disk.mesh.indices, frame.mesh.indices);
        prop_assert_eq!(from_disk.whitewater.len(), frame.whitewater.len());

        // One structurally hostile mutation must always be rejected cleanly.
        let hostile = case.mutated(&bytes);
        let rejected = read_bfluid_bytes(&hostile);
        prop_assert!(
            matches!(rejected, Err(FluidError::InvalidGeometry(_))),
            "hostile mutation {:?} was not rejected: {rejected:?}",
            case.mutation
        );

        // Arbitrary bytes either fail cleanly or are a canonical frame that re-encodes
        // to exactly the same buffer; they may never panic or lose information.
        if let Ok(junk_frame) = read_bfluid_bytes(&case.junk) {
            let reencoded = write_bfluid_bytes(&junk_frame).expect("decoded junk must re-encode");
            prop_assert_eq!(reencoded, case.junk);
        }
    })
    .property_id("P-FLUID-GPU-4")
    .title(".bfluid frames round-trip losslessly and hostile buffers are rejected")
    .seed(0xBAF1_00D4)
    .check();
}

// ---------------------------------------------------------------------------
// P-FLUID-GPU-5: OpenVDB binary invariants
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
enum VdbFault {
    None,
    ZeroResolution,
    BrickOutsideGrid,
    ZeroVoxelSize,
    WrongBrickPayload,
}

fn vdb_fault() -> Gen<VdbFault> {
    r#gen::frequency([
        (5, r#gen::constant(VdbFault::None)),
        (1, r#gen::constant(VdbFault::ZeroResolution)),
        (1, r#gen::constant(VdbFault::BrickOutsideGrid)),
        (1, r#gen::constant(VdbFault::ZeroVoxelSize)),
        (1, r#gen::constant(VdbFault::WrongBrickPayload)),
    ])
}

#[derive(Clone, Copy, Debug)]
struct VdbCase {
    frame: u32,
    resolution: u32,
    domain_min: [f32; 3],
    brick_count: usize,
    seed: u64,
    include_velocity: bool,
    fault: VdbFault,
}

fn vdb_case() -> Gen<VdbCase> {
    r#gen::tuple((
        r#gen::tuple((
            r#gen::u32_range(0..=100_000),
            r#gen::usize_range(0..=3),
            f32_in(-4.0..=4.0),
            f32_in(-4.0..=4.0),
            f32_in(-4.0..=4.0),
            r#gen::usize_range(0..=8),
            r#gen::u64_range(0..=u64::MAX),
            r#gen::bool(),
        )),
        vdb_fault(),
    ))
    .map(
        |((frame, res_index, x, y, z, brick_count, seed, include_velocity), fault)| VdbCase {
            frame,
            resolution: [8u32, 16, 24, 32][res_index],
            domain_min: [x, y, z],
            brick_count,
            seed,
            include_velocity,
            fault,
        },
    )
}

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn brick_coords(case: &VdbCase) -> Vec<[u32; 3]> {
    let dims = [
        case.resolution.div_ceil(8),
        case.resolution.div_ceil(8),
        case.resolution.div_ceil(8),
    ];
    let mut all = Vec::new();
    for z in 0..dims[2] {
        for y in 0..dims[1] {
            for x in 0..dims[0] {
                all.push([x, y, z]);
            }
        }
    }
    let mut state = case.seed;
    for index in (1..all.len()).rev() {
        let swap = (splitmix(&mut state) % (index as u64 + 1)) as usize;
        all.swap(index, swap);
    }
    all.truncate(case.brick_count.min(all.len()));
    all
}

fn vdb_brick(case: &VdbCase, coord: [u32; 3]) -> GasBrickData {
    let mut state =
        case.seed ^ (u64::from(coord[0]) << 40) ^ (u64::from(coord[1]) << 20) ^ u64::from(coord[2]);
    let mut brick = GasBrickData::new(coord, 300.0);
    for voxel in 0..brick.density.len() {
        let draw = splitmix(&mut state);
        let selector = (draw >> 56) as u8;
        brick.density[voxel] = if selector.is_multiple_of(23) {
            f32::NAN
        } else {
            ((draw >> 8) % 1000) as f32 / 1000.0
        };
        brick.temperature[voxel] = if selector.is_multiple_of(29) {
            f32::INFINITY
        } else {
            300.0 + ((draw >> 12) % 2200) as f32
        };
        brick.flame[voxel] = if selector.is_multiple_of(31) {
            f32::NEG_INFINITY
        } else {
            ((draw >> 16) % 400) as f32 / 100.0
        };
        brick.velocity[voxel] = [
            ((draw >> 20) % 200) as f32 * 0.01 - 1.0,
            ((draw >> 24) % 200) as f32 * 0.01 - 1.0,
            ((draw >> 28) % 200) as f32 * 0.01 - 1.0,
        ];
    }
    brick
}

fn vdb_frame(case: &VdbCase) -> GasVolumeFrame {
    let coords = brick_coords(case);
    let bricks: Vec<GasBrickData> = coords.iter().map(|c| vdb_brick(case, *c)).collect();
    let voxel_size = 1.0 / case.resolution as f32;
    let total_density = bricks
        .iter()
        .flat_map(|brick| brick.density.iter())
        .filter(|value| value.is_finite())
        .map(|value| f64::from(*value))
        .sum::<f64>()
        * f64::from(voxel_size).powi(3);
    let max_temp_k = bricks
        .iter()
        .flat_map(|brick| brick.temperature.iter())
        .filter(|value| value.is_finite())
        .copied()
        .fold(0.0f32, f32::max);
    GasVolumeFrame {
        frame: case.frame,
        resolution: [case.resolution; 3],
        domain_min: case.domain_min,
        voxel_size,
        active_bricks: bricks,
        total_density,
        max_temp_k,
        step_ms: 0.25,
    }
}

fn sanitized_brick(brick: &GasBrickData) -> GasBrickData {
    let clean = |value: f32| if value.is_finite() { value } else { 0.0 };
    GasBrickData {
        brick_coord: brick.brick_coord,
        density: brick.density.iter().copied().map(clean).collect(),
        temperature: brick.temperature.iter().copied().map(clean).collect(),
        flame: brick.flame.iter().copied().map(clean).collect(),
        velocity: brick
            .velocity
            .iter()
            .map(|velocity| [clean(velocity[0]), clean(velocity[1]), clean(velocity[2])])
            .collect(),
    }
}

fn without_uuid(bytes: &[u8]) -> Vec<u8> {
    let mut copy = bytes.to_vec();
    copy[VDB_UUID_START..VDB_UUID_START + VDB_UUID_LEN].fill(0);
    copy
}

/// Byte reader for the OpenVDB wire format that refuses to read past the end.
///
/// A truncated header is the failure mode this oracle exists for, so every single
/// read asserts that the requested span is inside the buffer: no descriptor, name or
/// body can silently fall back to zeros.
struct VdbReader<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> VdbReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, position: 0 }
    }

    /// Moves to `position`, which must be inside the file.
    fn seek(&mut self, position: usize) {
        assert!(
            position <= self.bytes.len(),
            "VDB offset {position} is past the end of the {}-byte file",
            self.bytes.len()
        );
        self.position = position;
    }

    fn take(&mut self, count: usize) -> &'a [u8] {
        let end = self
            .position
            .checked_add(count)
            .expect("VDB read offset overflow");
        assert!(
            end <= self.bytes.len(),
            "truncated VDB stream: {} + {count} bytes is past the {}-byte file",
            self.position,
            self.bytes.len()
        );
        let slice = &self.bytes[self.position..end];
        self.position = end;
        slice
    }

    fn u8(&mut self) -> u8 {
        self.take(1)[0]
    }

    fn u32(&mut self) -> u32 {
        let mut word = [0u8; 4];
        word.copy_from_slice(self.take(4));
        u32::from_le_bytes(word)
    }

    fn i32(&mut self) -> i32 {
        let mut word = [0u8; 4];
        word.copy_from_slice(self.take(4));
        i32::from_le_bytes(word)
    }

    fn i64(&mut self) -> i64 {
        let mut word = [0u8; 8];
        word.copy_from_slice(self.take(8));
        i64::from_le_bytes(word)
    }

    fn u64(&mut self) -> u64 {
        let mut word = [0u8; 8];
        word.copy_from_slice(self.take(8));
        u64::from_le_bytes(word)
    }

    fn f32(&mut self) -> f32 {
        let mut word = [0u8; 4];
        word.copy_from_slice(self.take(4));
        f32::from_le_bytes(word)
    }

    fn f64(&mut self) -> f64 {
        let mut word = [0u8; 8];
        word.copy_from_slice(self.take(8));
        f64::from_le_bytes(word)
    }

    /// Reads a length-prefixed OpenVDB string (`u32` byte count, then the bytes).
    fn name(&mut self) -> String {
        let length = self.u32() as usize;
        assert!(length <= 1024, "implausible VDB name length {length}");
        String::from_utf8(self.take(length).to_vec()).expect("VDB names are UTF-8")
    }

    /// Reads a MetaMap (`u32` count, then `name`, `type`, `u32` byte size, value)
    /// into a `name -> printable value` map.
    fn meta_map(&mut self) -> BTreeMap<String, String> {
        let count = self.u32();
        assert!(count <= 64, "implausible VDB metadata count {count}");
        let mut entries = BTreeMap::new();
        for _ in 0..count {
            let key = self.name();
            let type_tag = self.name();
            let size = self.u32() as usize;
            let raw = self.take(size);
            let mut value = VdbReader::new(raw);
            let printable = match type_tag.as_str() {
                "string" => String::from_utf8(value.take(size).to_vec())
                    .expect("VDB string metadata is UTF-8"),
                "float" => value.f32().to_string(),
                "int64" => value.i64().to_string(),
                "vec3i" => format!("{},{},{}", value.i32(), value.i32(), value.i32()),
                "bool" => (value.u8() != 0).to_string(),
                other => panic!("unexpected VDB metadata type {other}"),
            };
            assert_eq!(
                value.position,
                raw.len(),
                "metadata {key} declares {size} bytes but reads {}",
                value.position
            );
            entries.insert(key, printable);
        }
        entries
    }
}

/// One grid as its descriptor and its body describe it.
#[derive(Debug)]
struct ParsedGrid {
    name: String,
    type_name: String,
    grid_position: i64,
    block_position: i64,
    end_position: i64,
    class: String,
    base_resolution: String,
    voxel_size: f32,
    /// Index-to-world translation of the `UniformScaleTranslateMap`.
    translation: [f64; 3],
    /// Uniform index-to-world scale (the voxel size) of that map.
    scale: f64,
}

/// Parses the full OpenVDB 224 header, the grid descriptor table and every grid body
/// far enough to prove each descriptor points at a real, complete grid.
///
/// Returns the file UUID and the parsed grids. Any truncation, misordered offset,
/// missing body or renamed grid panics, which is what makes "the first 12 bytes look
/// right" an insufficient oracle.
fn parse_openvdb(bytes: &[u8]) -> (String, Vec<ParsedGrid>) {
    let mut reader = VdbReader::new(bytes);
    assert_eq!(reader.u64(), 0x0000_0000_5644_4220, "OpenVDB magic number");
    assert_eq!(reader.u32(), VDB_VERSION, "OpenVDB file format version");
    assert!(
        reader.u32() >= 11,
        "an OpenVDB 224 file must advertise library 11 or newer"
    );
    let _library_minor = reader.u32();
    assert_eq!(reader.u8(), 1, "hasGridOffsets must be set");
    let uuid = String::from_utf8(reader.take(VDB_UUID_LEN).to_vec()).expect("ASCII UUID");
    assert!(uuid.len() == VDB_UUID_LEN);
    assert!(uuid.bytes().all(|byte| byte.is_ascii_graphic()));
    for hyphen in [8, 13, 18, 23] {
        assert_eq!(
            uuid.as_bytes()[hyphen],
            b'-',
            "UUID group separator at byte {hyphen}"
        );
    }

    // File-level MetaMap, then the number of non-null grids.
    let _file_metadata = reader.meta_map();
    let grid_count = reader.i32();
    assert!(
        matches!(grid_count, 3 | 4),
        "a gas volume must hold 3 (scalar) or 4 (with velocity) grids, got {grid_count}"
    );

    let mut grids = Vec::with_capacity(grid_count as usize);
    for _ in 0..grid_count {
        let name = reader.name();
        let type_name = reader.name();
        let instance_parent = reader.name();
        assert!(
            instance_parent.is_empty(),
            "grid {name} must be written, not instanced from {instance_parent:?}"
        );
        let grid_position = reader.i64();
        let block_position = reader.i64();
        let end_position = reader.i64();

        // The writer records the position it is about to write at, so a descriptor
        // necessarily ends exactly where its grid body begins. Anything else means the
        // offsets were never patched and the file is not seekable.
        assert_eq!(
            grid_position,
            i64::try_from(reader.position).expect("file position fits in i64"),
            "grid {name} grid offset must be the end of its descriptor"
        );
        // An empty grid writes no node buffers, so its block and end offsets coincide.
        assert!(
            grid_position > 0 && block_position > grid_position && end_position >= block_position,
            "grid {name} offsets must be ordered and non-zero: grid={grid_position} block={block_position} end={end_position}"
        );
        assert!(
            usize::try_from(end_position).is_ok_and(|end| end <= bytes.len()),
            "grid {name} ends at {end_position}, past the {}-byte file",
            bytes.len()
        );

        // The body starts with the compression word, the grid MetaMap and the
        // index-to-world transform; the node buffers follow the tree topology.
        let mut body = VdbReader::new(bytes);
        body.seek(usize::try_from(grid_position).expect("validated grid offset"));
        assert_eq!(
            body.u32(),
            0x2,
            "grid {name} must be written with COMPRESS_ACTIVE_MASK"
        );
        let metadata = body.meta_map();
        assert_eq!(
            metadata.get("name").map(String::as_str),
            Some(name.as_str()),
            "grid {name} metadata name must match its descriptor"
        );
        let class = metadata.get("class").cloned().unwrap_or_default();
        let base_resolution = metadata
            .get("file_base_resolution")
            .cloned()
            .unwrap_or_default();
        let voxel_size = metadata
            .get("file_voxel_size")
            .and_then(|value| value.parse::<f32>().ok())
            .expect("the grid metadata must carry a float file_voxel_size");
        assert_eq!(
            body.name(),
            "UniformScaleTranslateMap",
            "grid {name} index-to-world transform"
        );
        let mut transform = [[0.0f64; 3]; 6];
        for vector in &mut transform {
            // Translation, scale, voxel size, inverse scale, inverse squared, twice inverse.
            *vector = [body.f64(), body.f64(), body.f64()];
        }
        assert!(
            body.position <= usize::try_from(block_position).expect("validated block offset"),
            "grid {name} topology must be written before its node buffers"
        );

        grids.push(ParsedGrid {
            name,
            type_name,
            grid_position,
            block_position,
            end_position,
            class,
            base_resolution,
            voxel_size,
            translation: transform[0],
            scale: transform[1][0],
        });
        // The next descriptor starts where this grid's body ends.
        reader.seek(usize::try_from(end_position).expect("validated end offset"));
    }

    assert_eq!(
        grids.last().map(|grid| grid.end_position),
        i64::try_from(bytes.len()).ok(),
        "the last grid must end exactly at the end of the file"
    );
    (uuid, grids)
}

/// Grid names and OpenVDB tree type names the writer must emit, in file order.
fn expected_grid_table(include_velocity: bool) -> Vec<(&'static str, &'static str)> {
    let mut grids = vec![
        ("density", "Tree_float_5_4_3"),
        ("temperature", "Tree_float_5_4_3"),
        ("flame", "Tree_float_5_4_3"),
    ];
    if include_velocity {
        grids.push(("velocity", "Tree_vec3s_5_4_3"));
    }
    grids
}

#[tear_pbt::test]
fn p_fluid_vdb_binary_invariants() {
    property(vdb_case(), |cx, case| {
        cx.collect(format!("{:?}", case.fault));
        let mut frame = vdb_frame(&case);
        match case.fault {
            VdbFault::None => {}
            VdbFault::ZeroResolution => frame.resolution[0] = 0,
            VdbFault::BrickOutsideGrid => {
                let dims = [
                    frame.resolution[0].div_ceil(8),
                    frame.resolution[1].div_ceil(8),
                    frame.resolution[2].div_ceil(8),
                ];
                let outside = [dims[0], 0, 0];
                if let Some(existing) = frame.active_bricks.first_mut() {
                    existing.brick_coord = outside;
                } else {
                    frame.active_bricks.push(GasBrickData::new(outside, 300.0));
                }
            }
            VdbFault::ZeroVoxelSize => frame.voxel_size = 0.0,
            VdbFault::WrongBrickPayload => {
                if let Some(brick) = frame.active_bricks.first_mut() {
                    brick.density.truncate(511);
                } else {
                    frame.voxel_size = f32::NAN;
                }
            }
        }

        if matches!(case.fault, VdbFault::None) {
            let bytes = write_vdb_bytes(&frame, case.include_velocity)
                .expect("valid sparse frame must serialise");
            prop_assert!(bytes.len() > 64);
            prop_assert_eq!(
                &bytes[..8],
                &[0x20, 0x42, 0x44, 0x56, 0x00, 0x00, 0x00, 0x00]
            );
            prop_assert_eq!(
                u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
                VDB_VERSION
            );
            let again =
                write_vdb_bytes(&frame, case.include_velocity).expect("deterministic write");
            prop_assert!(bytes == again, "OpenVDB output must be deterministic");

            // Parse the whole header, the grid descriptor table and every grid body.
            // A truncated, misordered or body-less header can no longer pass on the
            // first twelve bytes alone.
            let (uuid, grids) = parse_openvdb(&bytes);
            let expected = expected_grid_table(case.include_velocity);
            prop_assert!(
                grids.len() == expected.len(),
                "the file must hold exactly one grid per exported channel, got {} for {}",
                grids.len(),
                expected.len()
            );
            let resolution_text = format!(
                "{},{},{}",
                frame.resolution[0], frame.resolution[1], frame.resolution[2]
            );
            for (grid, (name, type_name)) in grids.iter().zip(&expected) {
                prop_assert!(
                    grid.name.as_str() == *name,
                    "grid descriptors must be ordered density, temperature, flame, velocity, got {}",
                    grid.name
                );
                prop_assert!(
                    grid.type_name.as_str() == *type_name,
                    "grid {} must use the OpenVDB tree type {type_name} for its value layout, got {}",
                    grid.name,
                    grid.type_name
                );
                let expected_class = if *name == "velocity" {
                    "unknown"
                } else {
                    "fog volume"
                };
                prop_assert!(
                    grid.class.as_str() == expected_class,
                    "grid {} must be a {expected_class} grid, got {}",
                    grid.name,
                    grid.class
                );
                prop_assert!(
                    grid.base_resolution.as_str() == resolution_text.as_str(),
                    "grid {} must record the frame resolution {resolution_text}, got {}",
                    grid.name,
                    grid.base_resolution
                );
                prop_assert!(
                    (grid.voxel_size - frame.voxel_size).abs()
                        <= frame.voxel_size.abs() * 1.0e-6,
                    "grid {} voxel size {} != frame {}",
                    grid.name,
                    grid.voxel_size,
                    frame.voxel_size
                );
                // The index-to-world map must be the frame's own voxel grid, not the
                // identity: a wrong scale or origin re-samples the whole volume.
                let scale = f64::from(frame.voxel_size);
                prop_assert!(
                    grid.scale == scale,
                    "grid {} transform scale {} != {}",
                    grid.name,
                    grid.scale,
                    scale
                );
                for axis in 0..3 {
                    let expected_origin = f64::from(frame.domain_min[axis]) + 0.5 * scale;
                    prop_assert!(
                        grid.translation[axis] == expected_origin,
                        "grid {} transform translation on axis {axis} is {} instead of {}",
                        grid.name,
                        grid.translation[axis],
                        expected_origin
                    );
                }
                // Every descriptor offset must be non-zero, ordered and inside the file.
                prop_assert!(
                    grid.grid_position > 0
                        && grid.block_position > grid.grid_position
                        && grid.end_position >= grid.block_position,
                    "grid {} descriptor offsets must be ordered: {:?}",
                    grid.name,
                    (
                        grid.grid_position,
                        grid.block_position,
                        grid.end_position
                    )
                );
                prop_assert!(
                    grid.end_position <= bytes.len() as i64,
                    "grid {} ends at {} in a {}-byte file",
                    grid.name,
                    grid.end_position,
                    bytes.len()
                );
            }

            // Distinct frames must not share a content UUID, so two exports can never be
            // mistaken for one another (a constant or truncated UUID fails here).
            let mut next_frame = frame.clone();
            next_frame.frame = frame.frame.wrapping_add(1);
            let next_bytes =
                write_vdb_bytes(&next_frame, case.include_velocity).expect("next frame");
            let (next_uuid, _) = parse_openvdb(&next_bytes);
            prop_assert!(
                uuid != next_uuid,
                "frames {} and {} share the UUID {uuid}",
                frame.frame,
                next_frame.frame
            );

            // The velocity flag is a distinct file: exactly one extra Vec3S grid, the
            // three scalar grids untouched, and its own content UUID, so a 3-grid and a
            // 4-grid export of the same voxels can never be confused (downstream caches
            // and VDB re-imports key on the header UUID).
            let other = expected_grid_table(!case.include_velocity);
            let other_bytes =
                write_vdb_bytes(&frame, !case.include_velocity).expect("the other grid set");
            let (other_uuid, other_grids) = parse_openvdb(&other_bytes);
            prop_assert_eq!(other_grids.len(), other.len());
            prop_assert!(
                other_grids.len() != grids.len(),
                "include_velocity={} must toggle the grid count",
                case.include_velocity
            );
            prop_assert!(
                other_uuid != uuid,
                "include_velocity={} and {} share the UUID {uuid}",
                case.include_velocity,
                !case.include_velocity
            );
            for (grid, (name, type_name)) in other_grids.iter().zip(&other) {
                prop_assert!(grid.name.as_str() == *name);
                prop_assert!(grid.type_name.as_str() == *type_name);
            }

            // NaN/Inf samples are written exactly like inactive zeros: the file is
            // byte-identical outside the content-UUID field.
            let cleaned = GasVolumeFrame {
                frame: frame.frame,
                resolution: frame.resolution,
                domain_min: frame.domain_min,
                voxel_size: frame.voxel_size,
                active_bricks: frame.active_bricks.iter().map(sanitized_brick).collect(),
                total_density: frame.total_density,
                max_temp_k: frame.max_temp_k,
                step_ms: frame.step_ms,
            };
            let sanitized = write_vdb_bytes(&cleaned, case.include_velocity)
                .expect("sanitized frame must serialise");
            prop_assert!(
                without_uuid(&bytes) == without_uuid(&sanitized),
                "non-finite voxels were not sanitized to the background value"
            );
        } else {
            let rejected = write_vdb_bytes(&frame, case.include_velocity);
            prop_assert!(
                matches!(
                    rejected,
                    Err(FluidError::InvalidConfig(_)) | Err(FluidError::InvalidState(_))
                ),
                "malformed VDB frame {:?} was not rejected: {rejected:?}",
                case.fault
            );
        }
    })
    .property_id("P-FLUID-GPU-5")
    .title("OpenVDB 224 headers, grid descriptors and bodies parse and sanitize non-finite voxels")
    .seed(0xBAF1_00D5)
    .check();
}

// ---------------------------------------------------------------------------
// P-FLUID-GPU-6: shrunk real-GPU physics invariants
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct GpuCase {
    resolution: u32,
    frames: u32,
}

fn gpu_case() -> Gen<GpuCase> {
    r#gen::tuple((r#gen::u32_range(0..=1), r#gen::u32_range(4..=7))).map(|(res, frames)| GpuCase {
        resolution: [16u32, 24][res as usize],
        frames,
    })
}

struct GpuRun {
    particles: Vec<GpuParticle>,
    particle_counts: Vec<u32>,
    stuck_peak: u32,
    triangle_count: usize,
}

fn run_gpu_scene(
    domain: &DomainConfig,
    emitters: &[LiquidEmitter],
    colliders: &[Collider],
    frames: u32,
) -> Result<GpuRun, String> {
    let mut session = FluidSession::new();
    session
        .init_domain(domain.clone())
        .map_err(|e| e.to_string())?;
    for emitter in emitters {
        session
            .add_emitter(emitter.clone())
            .map_err(|e| e.to_string())?;
    }
    for collider in colliders {
        session
            .add_obstacle(collider.clone())
            .map_err(|e| e.to_string())?;
    }
    let mut particle_counts = Vec::new();
    let mut stuck_peak = 0u32;
    for index in 0..frames {
        let telemetry = session.step_frame().map_err(|e| e.to_string())?;
        if telemetry.frame != index + 1 {
            return Err(format!(
                "frame {} was reported for step {}",
                telemetry.frame, index
            ));
        }
        if !telemetry.time_s.is_finite() || telemetry.time_s < 0.0 {
            return Err(format!(
                "non-finite time {} at frame {}",
                telemetry.time_s, index
            ));
        }
        let liquid = telemetry
            .liquid
            .ok_or_else(|| format!("frame {index} has no liquid telemetry"))?;
        if !liquid.max_speed.is_finite() || !liquid.step_ms.is_finite() {
            return Err(format!("non-finite liquid telemetry at frame {index}"));
        }
        if liquid.particle_count > domain.liquid.max_particles {
            return Err(format!(
                "particle count {} exceeds {}",
                liquid.particle_count, domain.liquid.max_particles
            ));
        }
        stuck_peak = stuck_peak.max(liquid.stuck_particles);
        particle_counts.push(liquid.particle_count);
    }
    let particles = session.read_particles().map_err(|e| e.to_string())?;
    let mesh = session.extract_mesh().map_err(|e| e.to_string())?;
    Ok(GpuRun {
        particles,
        particle_counts,
        stuck_peak,
        triangle_count: mesh.triangle_count(),
    })
}

#[tear_pbt::test]
fn p_fluid_gpu_physics_invariants() {
    if !gpu_available() {
        eprintln!("[P-FLUID-GPU-6] no wgpu adapter; skipping the real-GPU property");
        return;
    }
    let mut executed = 0usize;
    let pending = AtomicUsize::new(0);
    property(gpu_case(), |cx, case| {
        // Both arms of the probe: the sticky wall and an otherwise identical
        // non-adhesive baseline. Comparing against the baseline keeps the adhesion
        // oracle falsifiable instead of tautological.
        let (mut domain, emitters, colliders) = vertical_wall_adhesion_probe(true);
        let (mut slip_domain, slip_emitters, slip_colliders) =
            vertical_wall_adhesion_probe(false);
        for probe in [&mut domain, &mut slip_domain] {
            probe.resolution = [case.resolution; 3];
            probe.liquid.max_particles = 12_000;
            probe.liquid.pressure_iters = 10;
            probe.liquid.viscosity_iters = 3;
            probe.meshing.max_vertices = 200_000;
            probe.meshing.max_triangles = 200_000;
            prop_assert!(probe.validate().is_ok(), "GPU config must validate");
        }
        cx.collect(format!("res{}", case.resolution));
        executed += 1;

        let first = run_gpu_scene(&domain, &emitters, &colliders, case.frames)
            .expect("GPU liquid run must succeed");
        let second = run_gpu_scene(&domain, &emitters, &colliders, case.frames)
            .expect("GPU liquid replay must succeed");
        let slip = run_gpu_scene(&slip_domain, &slip_emitters, &slip_colliders, case.frames)
            .expect("non-adhesive baseline run must succeed");
        // One extra single-frame run captures the seeded population (bit-active count
        // and total mass) that every later frame of the closed domain must still hold.
        let seeded = run_gpu_scene(&domain, &emitters, &colliders, 1)
            .expect("seeded population run must succeed");

        prop_assert!(!first.particles.is_empty(), "the burst must seed particles");
        prop_assert_eq!(first.particle_counts.len(), case.frames as usize);
        // The domain is closed and the burst emitter is a one-shot, so the particles
        // seeded on frame 0 are the only ones that ever exist: every frame must report
        // exactly that seeded count.
        let initial_seeded = first.particle_counts[0];
        prop_assert!(initial_seeded > 0);
        for count in &first.particle_counts {
            prop_assert!(
                *count == initial_seeded,
                "closed-domain particle conservation: {count} != {initial_seeded}"
            );
        }

        let wall = colliders.first().expect("wall collider");
        let dx = domain.voxel_size();
        let mut clinging = 0usize;
        let (live_active, live_mass) = live_population(&first.particles);
        for particle in &first.particles {
            // Inactive budget slots keep their default zero position and are not part
            // of the live fluid, so they must not dilute any of the physics oracles.
            if particle.c2_flags[3].to_bits() & 1 == 0 {
                continue;
            }
            let position = [
                particle.pos_mass[0],
                particle.pos_mass[1],
                particle.pos_mass[2],
            ];
            let velocity = [
                particle.vel_vol[0],
                particle.vel_vol[1],
                particle.vel_vol[2],
            ];
            prop_assert!(
                position.iter().all(|lane| lane.is_finite()),
                "non-finite position {position:?}"
            );
            prop_assert!(
                velocity.iter().all(|lane| lane.is_finite()),
                "non-finite velocity {velocity:?}"
            );
            for axis in 0..3 {
                prop_assert!(
                    position[axis] >= domain.domain_min[axis] - dx
                        && position[axis] <= domain.domain_max[axis] + dx,
                    "particle escaped axis {axis}: {position:?}"
                );
            }
            let (normal, distance) = wall.evaluate_sdf(position);
            prop_assert!(
                normal.iter().all(|lane| lane.is_finite()),
                "non-finite wall normal {normal:?}"
            );
            // Half a voxel is strictly less than the wall's 0.30 m thickness, so a
            // particle this close to the surface can never be hiding inside the
            // obstacle where the SDF push-out would have to tunnel it back out.
            prop_assert!(
                distance >= -0.5 * dx,
                "particle penetrated the wall by {} m ({} voxels) at {position:?}",
                -distance,
                -distance / dx
            );
            if position[0] >= 0.10 && position[2] >= 0.35 {
                clinging += 1;
            }
        }
        // The bound must be falsifiable *and* thinner than the obstacle: a point in the
        // wall's core has to fail this very oracle, and half a voxel has to be less than
        // the wall thickness, so no particle can hide inside the obstacle.
        if let ColliderShape::Box {
            center,
            half_extents,
        } = &wall.shape
        {
            let (_, core_distance) = wall.evaluate_sdf(*center);
            prop_assert!(
                core_distance < -0.5 * dx,
                "the wall-penetration oracle must reject the wall core: {core_distance} m"
            );
            let thickness = 2.0 * half_extents[0].min(half_extents[1]).min(half_extents[2]);
            prop_assert!(
                0.5 * dx < thickness,
                "the allowed penetration {} m must stay below the {thickness} m wall thickness",
                0.5 * dx
            );
        }
        // Live-particle conservation: the closed domain must still hold exactly the
        // particles *and* the total mass it seeded. Comparing the adhesion arms against
        // each other alone would stay green if both lost the same particles.
        let (seeded_live, seeded_mass) = live_population(&seeded.particles);
        prop_assert!(
            live_active > 0,
            "the sticky run reported no live particles"
        );
        // Telemetry counts allocated slots, so it may exceed the live population but
        // can never under-count it.
        prop_assert!(
            seeded_live > 0 && seeded_live <= initial_seeded as usize,
            "telemetry counted {initial_seeded} slots but {seeded_live} particles were live after seeding"
        );
        prop_assert!(
            live_active == seeded_live,
            "the closed domain lost or gained live particles: {live_active} live of {seeded_live} seeded"
        );
        prop_assert!(
            live_mass > 0.0 && (live_mass - seeded_mass).abs() <= seeded_mass * 1.0e-6,
            "the closed domain lost live mass: {live_mass} kg of {seeded_mass} kg seeded"
        );
        prop_assert!(
            first.stuck_peak > 0 || clinging > 0,
            "sticky vertical wall retained no fluid (stuck={}, clinging={clinging})",
            first.stuck_peak
        );
        prop_assert!(
            first.triangle_count > 0,
            "Marching Cubes must extract the clinging surface"
        );

        // Same-device replay must be bit-identical, not merely close.
        prop_assert_eq!(second.particles.len(), first.particles.len());
        for (index, (a, b)) in first.particles.iter().zip(&second.particles).enumerate() {
            prop_assert!(
                particle_bits(a) == particle_bits(b),
                "GPU replay diverged at particle {index}"
            );
        }
        prop_assert_eq!(second.particle_counts, first.particle_counts);

        // Adhesion must change the outcome: the closed domain conserves the same
        // active particles in both arms, so the sticky wall has to retain more of
        // them (telemetry stuck peak) and hold the centre of mass higher (mean Z).
        prop_assert_eq!(slip.particle_counts.len(), case.frames as usize);
        prop_assert!(!slip.particles.is_empty(), "the baseline must seed particles");
        let (sticky_active, sticky_mean_z) = active_mean_z(&first.particles);
        let (slip_active, slip_mean_z) = active_mean_z(&slip.particles);
        prop_assert_eq!(sticky_active, slip_active);
        prop_assert!(sticky_active > 0, "no active particles in the sticky run");
        prop_assert!(
            first.stuck_peak > slip.stuck_peak,
            "adhesion oracle is vacuous: sticky stuck_peak={} must exceed non-sticky {}",
            first.stuck_peak,
            slip.stuck_peak
        );
        prop_assert!(
            sticky_mean_z > slip_mean_z,
            "sticky wall must retain fluid higher: mean_z sticky={sticky_mean_z:.4}m vs non-sticky {slip_mean_z:.4}m"
        );

        pending.fetch_add(1, Ordering::Relaxed);
    })
    .property_id("P-FLUID-GPU-6")
    .title("Shrunk real-GPU liquid scene keeps physics invariants and replays exactly")
    .seed(0xBAF1_00D6)
    .runs(5)
    .suppress_health_check(HealthCheck::TooSlow)
    .check();
    assert!(executed > 0, "the GPU property ran no cases");
    assert_eq!(
        pending.load(Ordering::Relaxed),
        executed,
        "every GPU case must have completed"
    );
}
/// Hard V2 mathematical fail-before-fix regression suite (GPU + CPU ergonomics):
/// 1. 4-cell wave MAC pressure residual divergence < 1e-3 (fails at 50% on 9a34899b)
/// 2. Reconstructed liquid volume drift < 10% across impact (fails at +71% on 9a34899b)
/// 3. 0 open boundary loops on closed Marching Cubes output (fails at 28 loops on 9a34899b)
/// 4. 2D thin-film conservative mass conservation & downward rivulet flow
/// 5. Fail-closed validation rejecting emitters inside colliders & stacked overlapping spheres
#[test]
fn p_fluid_v2_physics_and_ergonomics_regressions() {
    use ba_fluid_gpu::bench_scene::{ScenarioPreset, build_scenario};
    use ba_fluid_gpu::gpu_context::GpuContext;
    use ba_fluid_gpu::thin_film::{ThinFilmConfig, ThinFilmSolver};

    // --- CPU-only fail-closed ergonomics invariants (no GPU needed) ---
    // 1. All 6 high-level scenarios must validate strictly clean on Turn 1!
    for &scenario in &ScenarioPreset::ALL {
        let bundle = build_scenario(scenario, [48, 48, 48], 40_000);
        let mut s = FluidSession::new();
        s.init_domain(bundle.domain).unwrap();
        for e in bundle.liquid_emitters {
            s.add_emitter(e).unwrap();
        }
        for e in bundle.gas_emitters {
            s.add_gas_emitter(e).unwrap();
        }
        for c in bundle.colliders {
            s.add_obstacle(c).unwrap();
        }
        if let Some(tf) = bundle.thin_film {
            s.attach_thin_film(tf).unwrap();
        }
        if let Some(sw) = bundle.shallow_water {
            s.attach_shallow_water(sw).unwrap();
        }
        s.validate_scene_strict().unwrap_or_else(|e| {
            panic!("scenario {} failed strict validation: {e}", scenario.name())
        });
    }

    // 2. Emitter spawned inside a solid wall (Shot 5 bug) MUST fail closed with fix_hint!
    {
        let mut s = FluidSession::new();
        s.init_domain(valid_domain(32, SolverMode::Liquid)).unwrap();
        s.add_emitter(LiquidEmitter {
            keyframes: Vec::new(),
            phase: None,
            id: "inside_wall_core".into(),
            shape: LiquidEmitterShape::Sphere {
                center: [0.35, 0.0, 0.5],
                radius: 0.20,
            },
            initial_velocity: [4.0, 0.0, 0.0],
            continuous: false,
            particles_per_cell: 2,
            start_frame: 0,
            end_frame: Some(0),
            jitter: 0.25,
            enabled: true,
        })
        .unwrap();
        s.add_obstacle(Collider {
            id: "vertical_wall".into(),
            shape: ColliderShape::Box {
                center: [0.35, 0.0, 0.5],
                half_extents: [0.15, 0.45, 0.5],
            },
            linear_velocity: [0.0; 3],
            angular_velocity: [0.0; 3],
            keyframes: Vec::new(),
            pivot: None,
            sticky: true,
            friction_override: None,
            adhesion_override: None,
            enabled: true,
        })
        .unwrap();
        let err = s
            .validate_scene_strict()
            .expect_err("emitter inside solid wall must fail closed");
        let msg = err.to_string();
        assert!(msg.contains("EMITTER_INSIDE_COLLIDER"), "got: {msg}");
        assert!(msg.contains("Fix:"), "missing fix_hint: {msg}");
    }

    // 3. Stacking overlapping sphere emitters MUST fail closed with fix_hint!
    {
        let mut s = FluidSession::new();
        s.init_domain(valid_domain(32, SolverMode::Liquid)).unwrap();
        for i in 0..8 {
            s.add_emitter(LiquidEmitter {
                keyframes: Vec::new(),
                phase: None,
                id: format!("overlap_{i}"),
                shape: LiquidEmitterShape::Sphere {
                    center: [0.02 * i as f32, 0.0, 0.5],
                    radius: 0.15,
                },
                initial_velocity: [0.0, 0.0, -1.0],
                continuous: false,
                particles_per_cell: 2,
                start_frame: 0,
                end_frame: Some(0),
                jitter: 0.2,
                enabled: true,
            })
            .unwrap();
        }
        let err = s
            .validate_scene_strict()
            .expect_err("stacked overlapping emitters must fail closed");
        let msg = err.to_string();
        assert!(
            msg.contains("TOO_MANY_SIMULTANEOUS_EMITTERS") || msg.contains("OVERLAPPING_EMITTERS"),
            "got: {msg}"
        );
    }

    // --- Real-GPU hard mathematical invariants ---
    if !gpu_available() {
        return;
    }
    let ctx = GpuContext::acquire().expect("GPU must be available");

    // Gate 1: 4-cell longitudinal wave pressure projection residual < 1e-3 (was 50% on 9a34899b!)
    let (init_l2, res_l2) = ba_fluid_gpu::liquid_solver::measure_mac_pressure_wave_residual(
        ctx.clone(),
        [16, 16, 16],
        4,
        80,
    )
    .expect("MAC pressure wave test must run");
    let ratio = res_l2 / init_l2.max(1e-12);
    assert!(
        ratio < 1e-3,
        "P-FLUID-V2-PRESSURE: 4-cell wave residual ratio {ratio:.6e} >= 1e-3"
    );

    // Gate 2 & 3: 0 open boundary loops + reconstructed volume drift < 10% across impact
    let bundle = build_scenario(ScenarioPreset::WallSplatRivulets, [64, 64, 64], 60_000);
    let mut sess = FluidSession::new();
    sess.init_domain(bundle.domain).unwrap();
    for e in bundle.liquid_emitters {
        sess.add_emitter(e).unwrap();
    }
    for c in bundle.colliders {
        sess.add_obstacle(c).unwrap();
    }
    sess.step_frame().unwrap();
    let m0 = sess.extract_mesh().unwrap();
    assert_eq!(
        m0.open_boundary_stats(),
        (0, 0),
        "P-FLUID-V2-WATERTIGHT: pre-impact mesh has open loops"
    );
    let v0 = m0.signed_volume().abs();
    for _ in 0..5 {
        sess.step_frame().unwrap();
    }
    let m1 = sess.extract_mesh().unwrap();
    assert_eq!(
        m1.open_boundary_stats(),
        (0, 0),
        "P-FLUID-V2-WATERTIGHT: post-impact mesh has open loops"
    );
    let v1 = m1.signed_volume().abs();
    let drift = ((v1 - v0) / v0.max(1e-9)).abs();
    assert!(
        drift < 0.10,
        "P-FLUID-V2-VOLUME: reconstructed volume drift {:.2}% >= 10%",
        drift * 100.0
    );

    // Gate 4: 2D Thin-film mass conservation & downward rivulet flow on vertical wall
    let mut tf_cfg = ThinFilmConfig::arterial_blood_wall();
    tf_cfg.resolution = [96, 96];
    tf_cfg.open_bottom = false;
    tf_cfg.absorption_rate = 0.0;
    tf_cfg.yield_stress = 0.4;
    tf_cfg.hysteresis_pa = 0.8;
    let mut film = ThinFilmSolver::new(ctx, tf_cfg).unwrap();
    let seed_vol = 0.0010f32;
    film.deposit_splat(0.95, 1.40, 0.20, seed_vol).unwrap();
    let st0 = film.step_frame(1.0 / 24.0, None).unwrap();
    let mut st_end = st0;
    for _ in 0..18 {
        st_end = film.step_frame(1.0 / 24.0, None).unwrap();
    }
    let film_drift = ((st_end.total_volume_m3 - f64::from(seed_vol)) / f64::from(seed_vol)).abs();
    assert!(
        film_drift < 0.005,
        "P-FLUID-V2-THINFILM: mass drift {:.3}% >= 0.5%",
        film_drift * 100.0
    );
    assert!(
        st_end.center_of_mass_v < st0.center_of_mass_v - 0.005,
        "P-FLUID-V2-THINFILM: vertical film must flow downward ({:.4} -> {:.4})",
        st0.center_of_mass_v,
        st_end.center_of_mass_v
    );
}

/// P-FLUID-GPU-7: unlike a particles-only oracle this checks the *published*
/// surface and its reloaded, independently keyed droplet and receiver tracks.
#[test]
fn p_fluid_v3_moving_seal_stain_spray_and_optical_depth() {
    moving_seal(false);
}

/// P-FLUID-GPU-12: run the exact adversarial moving gate with an
/// Eulerian core, sticky leaves, and the automatic face atlas.
#[test]
fn p_fluid_v4_moving_seal_and_smooth_automatic_wetting() {
    moving_seal(true);
}

fn moving_seal(band: bool) {
    use ba_fluid_gpu::materials::material_preset_by_name;
    use ba_fluid_gpu::sequence::{Layer, Output, Sequence};
    use ba_fluid_gpu::wetting::{Face, Receiver};
    use serde_json::json;

    for label in [
        "arterial_blood",
        "thick_blood",
        "wall_splat_rivulets",
        "blood_spray",
        "swamp_plunge",
        "lake_splash",
        "water",
    ] {
        let look = material_preset_by_name(label).unwrap();
        let glass = look.as_liquid().unwrap();
        assert!(glass.transmission_weight >= 0.95 && glass.volume_absorption_density > 0.0);
        if matches!(label, "water" | "lake_splash" | "swamp_plunge") {
            assert!((glass.ior - 1.333).abs() < 0.001);
        } else {
            assert!((glass.ior - 1.38).abs() < 0.001);
            let thick = label == "thick_blood";
            assert_eq!(glass.clear_fraction, if thick { 0.25 } else { 0.35 });
            assert_eq!(glass.subsurface_radius, [1., 0.13, 0.07]);
            let sheet = glass.transmittance(0.002);
            let pool = glass.transmittance(0.15);
            // Direct-beam attenuation only: the chromatic random walk is a
            // separate surface closure. Check the thin and thick path regimes.
            let coefficients = if thick {
                [28., 210., 210.]
            } else {
                [22., 180., 180.]
            };
            for i in 0..3 {
                let sigma = coefficients[i] + glass.scattering_coefficient()[i];
                assert!((sheet[i] - (-0.002 * sigma).exp()).abs() < 1e-5);
                assert!((pool[i] - (-0.15 * sigma).exp()).abs() < 1e-5);
            }
            assert!(sheet[0] > 0.93 && sheet[1] < 0.71 && sheet[2] < 0.71);
            assert!(pool[0] < 0.025 && pool[1] < 1e-10 && pool[2] < 1e-10);
        }
    }
    if !gpu_available() {
        return;
    }
    let mut cfg = valid_domain(32, SolverMode::Liquid);
    cfg.resolution = [32, 48, 32];
    cfg.domain_min = [-0.4, -0.6, 0.0];
    cfg.domain_max = [0.4, 0.6, 0.8];
    cfg.fps = 60.0;
    cfg.liquid.max_particles = if band { 220_000 } else { 50_000 };
    cfg.liquid.narrow_band = Some(band);
    cfg.dry_witness = band.then_some(ba_fluid_gpu::DryWitness {
        min: [-0.4, -0.6, 0.],
        max: [0.4, 0., 0.8],
        through: 12,
    });
    cfg.liquid.whitewater.max_particles = 256;
    cfg.liquid.whitewater.lifetime_s = 0.22;
    cfg.liquid.whitewater.velocity_threshold = 0.8;
    cfg.liquid.whitewater.crest_threshold = 0.06;
    cfg.meshing.surface_scale = 2;
    cfg.meshing.max_vertices = 300_000;
    cfg.meshing.max_triangles = 400_000;
    let mut s = FluidSession::new();
    s.init_domain(cfg).unwrap();
    s.add_emitter(LiquidEmitter {
        keyframes: Vec::new(),
        phase: None,
        id: "head".into(),
        shape: LiquidEmitterShape::Box {
            min: [-0.33, 0.065, 0.04],
            max: [0.33, 0.52, 0.6],
        },
        initial_velocity: [0.0, -2.3, 0.0],
        particles_per_cell: 4,
        continuous: false,
        start_frame: 0,
        end_frame: None,
        jitter: 0.35,
        enabled: true,
    })
    .unwrap();
    for side in [-1.0, 1.0] {
        let c = serde_json::from_value(json!({
            "id":if side<0.0{"L"}else{"R"},
            "shape":{"Box":{"center":[0.21*side,0.0,0.40],"half_extents":[0.21,0.017,0.41]}},
            "keyframes":[{"frame":12},{"frame":27,"translation":[0.43*side,0,0]}],
            "linear_velocity":[0,0,0],"angular_velocity":[0,0,0],"sticky":band,"enabled":true
        }))
        .unwrap();
        s.add_obstacle(c).unwrap();
    }
    if !band {
        s.set_receivers(&[Receiver {
            collider: "L".into(),
            face: Face::PositiveY,
            resolution: [28, 48],
        }])
        .unwrap();
    }
    s.validate_scene_strict().unwrap();
    let cache = tempfile::tempdir().unwrap();
    let mut seq = Sequence::new(&s, 1, 36, Output::default()).unwrap();
    let mut initial = 0.0;
    let mut material_volume = None;
    let mut feather = 0;
    let mut old = 0;
    let mut last = 0;
    let mut emitted = 0;
    let mut at_hold = 0;
    for f in 1..=36 {
        let l = s.step_frame().unwrap().liquid.unwrap();
        assert!(l.max_speed < 50.0);
        if band {
            let b = l.band.unwrap();
            let v = b.grid_volume_m3 + b.particle_volume_m3;
            let start = *material_volume.get_or_insert(v);
            assert!((v / start - 1.).abs() < 1e-5);
        }
        let primary = s.read_particles().unwrap();
        let secondary = s.read_whitewater().unwrap();
        assert_eq!(secondary.len(), l.whitewater_count as usize);
        let surface = seq
            .capture(&mut s, Layer::Liquid, f, Some(cache.path()))
            .unwrap()
            .unwrap();
        let mesh = &surface.mesh;
        let gap = 0.43 * ((f as f32 - 12.0) / 15.0).clamp(0.0, 1.0);
        let clear = |x: f32, y: f32| y >= 0.017 || (f > 12 && (y <= -0.017 || x.abs() < gap));
        assert!(
            primary.iter().all(|p| clear(p.pos_mass[0], p.pos_mass[1])),
            "primary leak F{f}"
        );
        assert!(
            secondary
                .iter()
                .all(|p| clear(p.pos_life[0], p.pos_life[1])),
            "drop leak F{f}"
        );
        assert!(
            mesh.positions.iter().all(|p| clear(p[0], p[1])),
            "mesh leak F{f}"
        );
        if f == 1 {
            initial = mesh.signed_volume();
            assert!(initial > 0.12);
        }
        assert!(
            (mesh.signed_volume() / initial - 1.0).abs() < if band { 0.005 } else { 0.05 },
            "volume F{f}: {} vs {initial}",
            mesh.signed_volume()
        );
        if [1, 12, 22, 36].contains(&f) {
            assert_eq!(mesh.open_boundary_stats(), (0, 0));
        }
        let spray = seq
            .capture(&mut s, Layer::Spray, f, Some(cache.path()))
            .unwrap()
            .unwrap();
        assert_eq!(spray.mesh.vertex_count(), secondary.len());
        emitted += secondary.len();
        for w in &secondary {
            assert_eq!(w.meta[1], 0.22);
            assert!((0.0..=0.22).contains(&w.pos_life[3]));
            old += usize::from(w.meta[1] - w.pos_life[3] > 2.0 / 60.0);
        }
        let wet = seq
            .capture(&mut s, Layer::Wetting, f, Some(cache.path()))
            .unwrap()
            .unwrap();
        if band && !wet.mesh.is_empty() {
            assert_eq!(wet.mesh.open_boundary_stats(), (0, 0));
            feather += wet.scalars[1]
                .1
                .iter()
                .filter(|&&m| m > 0.02 && m < 0.95)
                .count();
        }
        if f == 12 {
            at_hold = s
                .wetting_state()
                .unwrap()
                .iter()
                .filter(|c| c[3] > 0.1)
                .count();
        }
        last = primary.iter().filter(|p| p.pos_mass[1] < -0.1).count();
    }
    assert!(at_hold > 0 && last > 100 && old > 0);
    let final_wet = s
        .wetting_state()
        .unwrap()
        .iter()
        .filter(|c| c[3] > 0.1)
        .count();
    assert!(final_wet * 2 >= at_hold);
    seq.seal(cache.path()).unwrap();
    let reloaded = Sequence::open(cache.path()).unwrap();
    let mut loaded = 0;
    for f in (1..=36).rev() {
        let points = reloaded.load(cache.path(), Layer::Spray, f).unwrap();
        loaded += points.mesh.vertex_count();
        assert!(
            points
                .scalars
                .iter()
                .all(|(_, data)| data.len() == points.mesh.vertex_count())
        );
    }
    assert_eq!(loaded, emitted);
    let stain = reloaded.load(cache.path(), Layer::Wetting, 36).unwrap();
    assert!(!stain.mesh.is_empty());
    if band {
        let stats = s.band_summary().unwrap();
        assert!(stats.retired > 0 && stats.reseeded > 0 && stats.peak_grid_volume_m3 > 0.);
        assert_eq!(seq.summary()["wetting"]["receivers"], 12);
        assert!(stain.mesh.positions.iter().all(|p| p[0].abs() > 0.42));
        assert!(feather > 50);
    } else {
        assert!(stain.mesh.positions.iter().all(|p| p[0] < -0.42));
    }
    eprintln!(
        "band={band}: {last} downstream, {loaded} droplets ({old} aged), wet texels {at_hold}->{final_wet}"
    );
}

/// P-FLUID-GPU-8: three interior shaft walls should stain at the *actual*
/// contact points. The fourth, polished side is a negative control. Vary
/// authoring order so atlas ids cannot accidentally refer to primitive ids.
#[test]
fn p_fluid_auto_receivers_cover_both_returns_and_back_not_polished_faces() {
    use ba_fluid_gpu::sequence::{Layer, Output, Sequence};
    if !gpu_available() {
        return;
    }
    let sides = [
        (
            "return-l",
            [-0.32, 0., 0.],
            [0.03, 0.30, 0.34],
            [-1., 0., 0.],
            true,
        ),
        (
            "back",
            [0., 0.32, 0.],
            [0.30, 0.03, 0.34],
            [0., 1., 0.],
            true,
        ),
        (
            "return-r",
            [0.32, 0., 0.],
            [0.03, 0.30, 0.34],
            [1., 0., 0.],
            true,
        ),
        (
            "polished",
            [0., -0.32, 0.],
            [0.30, 0.03, 0.34],
            [0., -1., 0.],
            false,
        ),
    ];
    for start in 0..4 {
        let mut d = valid_domain(32, SolverMode::Liquid);
        d.domain_min = [-0.4; 3];
        d.domain_max = [0.4; 3];
        d.fps = 60.;
        d.gravity = [0.; 3];
        let mut s = FluidSession::new();
        s.init_domain(d).unwrap();
        for i in 0..4 {
            let (id, center, half_extents, n, sticky) = sides[(start + i) % 4];
            s.add_obstacle(Collider {
                id: id.into(),
                shape: ColliderShape::Box {
                    center,
                    half_extents,
                },
                sticky,
                enabled: true,
                keyframes: vec![],
                pivot: None,
                linear_velocity: [0.; 3],
                angular_velocity: [0.; 3],
                adhesion_override: None,
                friction_override: None,
            })
            .unwrap();
            s.add_emitter(LiquidEmitter {
                keyframes: Vec::new(),
                phase: None,
                id: format!("splash-{id}"),
                shape: LiquidEmitterShape::Sphere {
                    center: n.map(|x| x * 0.15),
                    radius: 0.055,
                },
                initial_velocity: n.map(|x| x * 3.),
                particles_per_cell: 3,
                jitter: 0.36,
                continuous: false,
                start_frame: 0,
                end_frame: None,
                enabled: true,
            })
            .unwrap();
        }
        let dir = tempfile::tempdir().unwrap();
        let output = Output {
            layers: Some(vec![Layer::Wetting]),
            ..Output::default()
        };
        let mut seq = Sequence::new(&s, 1, 6, output).unwrap();
        assert_eq!(seq.summary()["wetting"]["receivers"], 18);
        for f in 1..=6 {
            s.step_frame().unwrap();
            seq.capture(&mut s, Layer::Wetting, f, Some(dir.path()))
                .unwrap();
        }
        seq.seal(dir.path()).unwrap();
        let saved = Sequence::open(dir.path()).unwrap();
        let end = saved.load(dir.path(), Layer::Wetting, 6).unwrap();
        let first = saved.load(dir.path(), Layer::Wetting, 1).unwrap();
        assert!(first.mesh.positions.is_empty());
        assert_eq!(end.mesh.open_boundary_stats(), (0, 0));
        let mut found = [false; 4];
        let mut feather = 0;
        for (i, pair) in end.mesh.positions.as_chunks::<2>().0.iter().enumerate() {
            let [x, y, _] = pair[1];
            let mask = end.scalars[1].1[2 * i];
            assert!((0.0..=1.0).contains(&mask));
            feather += usize::from(mask > 0.02 && mask < 0.95);
            for (k, d) in [-x, y, x, -y].into_iter().enumerate() {
                found[k] |= (d - 0.29).abs() < 0.0001 && mask > 0.1;
            }
        }
        assert_eq!(found, [true, true, true, false], "start {start}");
        assert!(
            feather > 50,
            "clipped binary halo: {feather} fractional samples"
        );
        let again = saved.load(dir.path(), Layer::Wetting, 6).unwrap();
        assert_eq!(again.mesh.positions, end.mesh.positions);
        assert_eq!(again.scalars, end.scalars);
    }
}

/// Distinguish a smooth, oblique contour from a Manhattan staircase.
/// Measure geometric side edges after a real GPU step, without assuming
/// the tessellator's vertex order or its choice of cell diagonals.
#[tear_pbt::test]
fn p_fluid_subcell_diagonals_follow_euclidean_not_grid_distance() {
    use ba_fluid_gpu::gpu_context::GpuContext;
    use ba_fluid_gpu::thin_film::{ThinFilmConfig, ThinFilmSolver};
    if !gpu_available() {
        return;
    }
    let ctx = GpuContext::acquire().unwrap();
    let cases = r#gen::tuple((f32_in(0.34..=0.89), f32_in(-0.5..=0.5)));
    property(cases, |_, (slope, offset)| {
        let config = ThinFilmConfig {
            resolution: [64, 64],
            origin: [0.; 3],
            tangent_u: [1., 0., 0.],
            tangent_v: [0., 1., 0.],
            width_m: 0.384,
            height_m: 0.384,
            gravity: [0.; 3],
            surface_tension: 0.,
            ..Default::default()
        };
        let mut film = ThinFilmSolver::new(ctx.clone(), config).unwrap();
        let grid = (0..64 * 64)
            .map(|i| {
                let x = (i % 64) as f32 - 31.5;
                let y = (i / 64) as f32 - 31.5;
                let h = (2.6 - (y - x * slope - offset).abs()).clamp(0., 1.);
                [0.0005 * h, 0., 0., h]
            })
            .collect::<Vec<_>>();
        film.write_state(&grid).unwrap();
        film.step_frame(1. / 120., None).unwrap();
        let state = film.read_state().unwrap();
        let mesh = film.extract_mesh(1e-6, 1.).unwrap();
        prop_assert_eq!(film.read_state().unwrap(), state);
        prop_assert_eq!(mesh.open_boundary_stats(), (0, 0));
        let mut length = 0.;
        let mut width = 0.;
        for tri in mesh.indices.as_chunks::<3>().0 {
            let p = tri.map(|i| mesh.positions[i as usize]);
            if p.iter().filter(|v| v[2] == 0.).count() != 2 {
                continue;
            }
            let mut edge = p.iter().filter(|v| v[2] == 0.);
            let a = edge.next().unwrap();
            let b = edge.next().unwrap();
            if (0.04..0.34).contains(&a[0]) {
                length += (a[0] - b[0]).hypot(a[1] - b[1]);
                width += (a[0] - b[0]).abs();
            }
        }
        let expected = width * 1.0_f32.hypot(slope);
        prop_assert!(width > 0.58 && width < 0.62);
        prop_assert!(
            (length / expected - 1.).abs() < 0.045,
            "contour length {length}, expected {expected} at slope {slope}"
        );
    })
    .property_id("P-FLUID-GPU-9")
    .title("Thin-film edges track diagonal length across subcell phase shifts")
    .seed(0xBAF1_00D9)
    .runs(12)
    .suppress_health_check(HealthCheck::TooSlow)
    .check();
}

/// Area-weighted RMS surface slope on the interior of a quiescent box.
/// This uses actual face cross-products; custom normals or denoising can't
/// improve the statistic. Vary the subcell phase with the source jitter.
fn settled_patch(jitter: f32, filtered: bool) -> f64 {
    let mut d = valid_domain(48, SolverMode::Liquid);
    d.domain_min = [-0.24, -0.24, 0.];
    d.domain_max = [0.24, 0.24, 0.48];
    d.gravity = [0.; 3];
    d.fps = 100.;
    d.liquid.max_particles = 325_000;
    d.liquid.whitewater.enabled = false;
    d.liquid.narrow_band = Some(true);
    if !filtered {
        d.meshing.sdf_smoothing_iters = 0;
        d.meshing.taubin_iters = 0;
    }
    let mut s = FluidSession::new();
    s.init_domain(d).unwrap();
    s.add_emitter(LiquidEmitter {
        keyframes: Vec::new(),
        phase: None,
        id: "level".into(),
        shape: LiquidEmitterShape::Box {
            min: [-0.196, -0.196, 0.01],
            max: [0.196, 0.196, 0.145],
        },
        initial_velocity: [0.; 3],
        particles_per_cell: 3,
        continuous: false,
        start_frame: 0,
        end_frame: None,
        enabled: true,
        jitter,
    })
    .unwrap();
    let mut reference = None;
    for _ in 0..4 {
        let t = s.step_frame().unwrap().liquid.unwrap();
        let b = t.band.unwrap();
        let total = b.particle_volume_m3 + b.grid_volume_m3;
        let v = *reference.get_or_insert(total);
        assert!((total / v - 1.).abs() < 1e-6);
        assert!(b.grid_volume_m3 > 0.001);
    }
    let band = s.band_summary().unwrap();
    assert!(band.retired > 0 && band.refined > 0);
    let mesh = s.extract_mesh().unwrap();
    assert_eq!(mesh.open_boundary_stats(), (0, 0));
    let mut area = 0.;
    let mut slopes = 0.;
    for tri in mesh.indices.as_chunks::<3>().0 {
        let [a, b, c] = tri.map(|i| mesh.positions[i as usize]);
        if [a, b, c]
            .iter()
            .any(|p| p[0].abs() > 0.14 || p[1].abs() > 0.14 || p[2] < 0.1)
        {
            continue;
        }
        let nz = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        if nz <= 1e-10 {
            continue;
        }
        let nx = (b[1] - a[1]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[1] - a[1]);
        let ny = (b[2] - a[2]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[2] - a[2]);
        area += f64::from(nz);
        slopes += f64::from((nx * nx + ny * ny) / nz);
    }
    assert!(area > 0.14);
    (slopes / area).sqrt()
}

#[tear_pbt::test]
fn p_fluid_v4_narrow_band_and_geometric_smoothing() {
    if !gpu_available() {
        return;
    }
    let _ctx = ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap();
    property(f32_in(0.58..=0.93), |_, jitter| {
        let raw = settled_patch(jitter, false);
        let smooth = settled_patch(jitter, true);
        prop_assert!(
            smooth < 0.8 * raw,
            "RMS slope {raw} -> {smooth} for {jitter}"
        );
    })
    .property_id("P-FLUID-GPU-10")
    .title("Narrow-Band ownership conserves volume; filtered geometry reduces RMS slope")
    .seed(0xBAF1_0010)
    .runs(4)
    .suppress_health_check(HealthCheck::TooSlow)
    .check();
}

#[tear_pbt::test]
fn p_fluid_heightfield_mass_positivity_and_rest() {
    use ba_fluid_gpu::{
        capillary::{CapillaryConfig, Drop, Rain},
        shallow_water::{ShallowWaterConfig, ShallowWaterSolver},
    };
    if !gpu_available() {
        return;
    }
    let ctx = ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap();
    let cases = r#gen::tuple((
        f32_in(-0.18..=0.18),
        r#gen::u32_range(1..=10000),
        r#gen::u32_range(1..=4),
    ));
    property(cases, |_, (slope, seed, start)| {
        let mut cfg = ShallowWaterConfig {
            resolution: [32, 16],
            size_xy: [0.64, 0.32],
            origin_xy: [0.; 2],
            base_depth_m: 0.0005,
            surface_z: 4096.,
            bed: (0..512)
                .map(|i| slope * ((i % 32) as f32 - 16.) * 0.02 + 0.005 * ((i + seed) as f32).sin())
                .collect(),
            ..Default::default()
        };
        let mut lake = ShallowWaterSolver::new(ctx.clone(), cfg.clone()).unwrap();
        for _ in 0..6 {
            lake.step_frame(1. / 60.).unwrap();
        }
        prop_assert!(
            lake.read_state()
                .unwrap()
                .iter()
                .zip(&cfg.bed)
                .all(|(s, z)| if *z >= cfg.base_depth_m {
                    s[..3] == [0.; 3]
                } else {
                    s[0] > 0. && s[1].hypot(s[2]) < 1e-6 * s[0]
                })
        );
        cfg.capillary = Some(CapillaryConfig {
            local_depth_m: Some(0.001),
            rain: Some(Rain {
                rate_mm_hr: 50.,
                total_depth_mm: None,
                drop_radius_m: 0.001,
                seed: seed.into(),
                start_frame: start,
                end_frame: start + 2,
            }),
            drops: (0..6)
                .map(|i| Drop {
                    frame: start + i / 3,
                    center: [0.12 * (i % 3) as f32, 0.15],
                    radius_m: 0.005,
                    impulse_m_s: -0.03,
                    volume_ml: 0.7,
                })
                .collect(),
            ..Default::default()
        });
        let mut sw = ShallowWaterSolver::new(ctx.clone(), cfg).unwrap();
        for frame in 1..=8u32 {
            let step = sw.step_frame(1. / 60.).unwrap();
            prop_assert!(step.peak_cfl <= 0.34001);
            let elapsed = (frame + 1).saturating_sub(start);
            let expected =
                0.64 * 0.32 * (0.001 + 50. / 3_600_000. * f64::from(elapsed.min(3)) / 60.)
                    + 2.1e-6 * f64::from(elapsed.min(2));
            prop_assert!((step.total_volume_m3 / expected - 1.).abs() < 1e-4);
            prop_assert!(sw.read_state().unwrap().iter().all(|s| s[0] >= 0.));
        }
    })
    .seed(0xbaf1_0027)
    .runs(12)
    .suppress_health_check(HealthCheck::TooSlow)
    .check();
}

#[tear_pbt::test]
fn p_fluid_uv_skin_bounds() {
    let mut session = FluidSession::new();
    session
        .init_domain(valid_domain(16, SolverMode::Liquid))
        .unwrap();
    session.add_obstacle(serde_json::from_value(serde_json::json!({
        "id":"skin","shape":{"TriangleMesh":{"vertices":[[0,0,0],[0.04,0,0],[0,0.04,0]],"triangles":[[0,1,2]]}},
        "linear_velocity":[0,0,0],"angular_velocity":[0,0,0],"sticky":true,"enabled":true
    })).unwrap()).unwrap();
    property(
        r#gen::tuple((r#gen::u32_range(32..=96), f32_in(0.1..=0.45))),
        |_, (size, d)| {
            let narrow = d + 0.15 / size as f32;
            let uv = ba_fluid_gpu::wetting::UvBake::new(
                &session,
                "skin",
                &[[[d, d], [narrow, d], [d, 0.95]]],
                size,
            )
            .unwrap();
            let cells: Vec<_> = (0..1024)
                .map(|i| [0.001 * (i % 2) as f32, 0.01, 0., (i % 2) as f32])
                .collect();
            let pixels = uv.sample(&cells).unwrap();
            prop_assert_eq!(pixels.len(), (size * size) as usize);
            prop_assert!(pixels.iter().any(|p| p[0] > 0. && p[0] < 1.));
            prop_assert!(pixels.iter().all(|p| (0.0..=1.).contains(&p[0])
                && (0.0..=0.001001).contains(&p[1])
                && (0.0..=0.010001).contains(&p[2])));
        },
    )
    .seed(0xbaf1_0028)
    .check();
}

#[tear_pbt::test]
fn p_fluid_v4_capillary_wake_and_grout() {
    use ba_fluid_gpu::{
        LiquidRecipe,
        capillary::{CapillaryConfig, Grout, Pool},
        sequence::{Layer, Output, Sequence},
        shallow_water::ShallowWaterConfig,
    };
    use serde_json::json;
    if !gpu_available() {
        return;
    }
    let _ctx = ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap();
    property(f32_in(2.8..=4.2), |_, yield_pa| {
        let mut domain = valid_domain(32, SolverMode::Liquid);
        domain.fps = 96.;
        let request = json!({
            "preset": "blood", "roughness": 0.032, "adhesion": {"strength": 11.0}
        });
        let recipe = LiquidRecipe::resolve(None, request).unwrap();
        recipe.clone().apply(&mut domain);
        let mut s = FluidSession::new();
        s.init_domain(domain).unwrap();
        let blade = json!({
            "id": "blade",
            "shape":{"Box":{
                "center":[-0.07,-0.031,0.011], "half_extents":[0.003,0.025,0.01]
            }},
            "keyframes":[{"frame":1},{"frame":18,"translation":[0.034,0,0]}],
            "linear_velocity":[0,0,0], "angular_velocity":[0,0,0], "sticky":false, "enabled":true
        });
        s.add_obstacle(serde_json::from_value(blade).unwrap())
            .unwrap();
        s.attach_shallow_water(ShallowWaterConfig {
            resolution: [512; 2],
            origin_xy: [-0.256; 2],
            size_xy: [0.512; 2],
            base_depth_m: 0.0026,
            surface_z: 0.0026,
            drag_rate: 9.,
            sponge_border: false,
            capillary: Some(CapillaryConfig {
                pool: Some(Pool {
                    center: [0.; 2],
                    radii: [0.093; 2],
                    depth_m: None,
                }),
                grout: Some(Grout {
                    spacing: [0.36; 2],
                    offset: [0.; 2],
                    width_m: 0.007,
                    depth_m: 0.0021,
                }),
                driver: Some("blade".into()),
                yield_pa,
                ..Default::default()
            }),
            ..Default::default()
        })
        .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let layer = Layer::ShallowWater;
        let mut seq = Sequence::new(
            &s,
            1,
            36,
            Output {
                stride: 35,
                layers: Some(vec![layer]),
                ..Default::default()
            },
        )
        .unwrap();
        let mut reference = None;
        let mut final_mesh = None;
        for f in 1..=36 {
            let frame = s.step_frame().unwrap();
            prop_assert!(frame.liquid.is_none());
            let volume = frame.shallow_water.unwrap().total_volume_m3;
            let initial = *reference.get_or_insert(volume);
            prop_assert!((volume / initial - 1.).abs() < 1e-5);
            if f == 1 || f == 36 {
                final_mesh = seq.capture(&mut s, layer, f, Some(dir.path())).unwrap();
            }
        }
        let cells = s.shallow_water_state().unwrap();
        let front = |y: usize| {
            (256_usize..512)
                .rfind(|&x| cells[x + y * 512][0] > 0.00015)
                .unwrap()
        };
        prop_assert!(front(256) > front(268) + 9);
        seq.seal(dir.path()).unwrap();
        let saved = Sequence::open(dir.path()).unwrap();
        prop_assert_eq!(saved.optics.as_ref(), Some(&recipe.optics));
        let after = saved.load(dir.path(), layer, 36).unwrap();
        let before = saved.load(dir.path(), layer, 1).unwrap();
        let peak = |surface: &ba_fluid_gpu::sequence::Surface| {
            let wave = &surface
                .scalars
                .iter()
                .find(|v| v.0 == "capillary")
                .unwrap()
                .1;
            surface
                .mesh
                .positions
                .iter()
                .zip(wave)
                .filter(|(p, _)| p[0] > -0.018)
                .map(|(_, z)| z.abs())
                .fold(0., f32::max)
        };
        // No disturbance at rest; wave has propagated at least 15 mm
        // beyond the final blade footprint, after the blade has stopped.
        prop_assert_eq!(peak(&before), 0.);
        prop_assert!(peak(&after) > 1e-6);
        prop_assert_eq!(after.mesh.open_boundary_stats(), (0, 0));
        let original = final_mesh.unwrap();
        prop_assert_eq!(after.mesh.positions, original.mesh.positions);
        prop_assert_eq!(after.mesh.normals, original.mesh.normals);
    })
    .property_id("P-FLUID-GPU-11")
    .title("512² capillary wake leaves a keyed blade; recessed channels lead pinned flats")
    .seed(0xBAF1_0011)
    .runs(3)
    .suppress_health_check(HealthCheck::TooSlow)
    .check();
}

/// Replaying a sealed take must not lose phase identity or change its color,
/// even when marker splitting and grid handoff are active.
#[tear_pbt::test]
fn p_fluid_v5_palette_conservation_and_cache() {
    use ba_fluid_gpu::{
        LiquidRecipe, PhaseConfig,
        sequence::{Layer, Output, Sequence},
    };
    if !gpu_available() {
        return;
    }
    let _ctx = ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap();
    property(
        r#gen::tuple((f32_in(1.2..=5.), f32_in(0.1..=6.))),
        |_, (contrast, rate)| {
            let mut d = valid_domain(24, SolverMode::Liquid);
            let recipe = LiquidRecipe::resolve(
                None,
                serde_json::json!({
                    "preset":"water","mixing_rate":rate,"narrow_band":true,"max_particles":90000,
                    "surface_particles_per_cell":4,"whitewater":{"max_particles":4096},
                    "foam":{"edge_affinity":contrast}
                }),
            )
            .unwrap();
            prop_assert_eq!(recipe.physics.foam.edge_affinity, contrast);
            prop_assert_eq!(
                recipe.physics.foam.tint,
                ba_fluid_gpu::FoamConfig::from_preset(LiquidPreset::Water).tint
            );
            recipe.apply(&mut d);
            d.fps = 96.;
            let phase = PhaseConfig {
                rest_density: Some(1000. * contrast),
                viscosity: Some(1.5),
                color: Some([0.8, 0., 0.]),
                ..Default::default()
            };
            prop_assert_eq!(phase.resolve(&d).unwrap().physics.mixing_rate, rate);
            let mut s = FluidSession::new();
            s.init_domain(d).unwrap();
            for (i, x) in [-0.8, 0.].into_iter().enumerate() {
                let mut e = valid_liquid_emitter();
                e.id = format!("source{i}");
                e.shape = LiquidEmitterShape::Box {
                    min: [x, -0.6, -0.9],
                    max: [x + 0.8, 0.6, 0.1],
                };
                e.initial_velocity = [if i == 0 { 0.6 } else { -0.6 }, 0., 0.];
                e.phase = (i == 1).then(|| phase.clone());
                e.continuous = false;
                e.start_frame = 0;
                e.particles_per_cell = 3;
                s.add_emitter(e).unwrap();
            }
            let mut initial = None;
            for _ in 0..8 {
                let step = s.step_frame().unwrap().liquid.unwrap();
                prop_assert_eq!(step.primary_speed_clamps, 0);
                let particles = s.read_particles().unwrap();
                let dye = particles
                    .iter()
                    .map(|p| f64::from(p.vel_vol[3] * p.phase_fractions()[1]))
                    .sum::<f64>();
                let reference = *initial.get_or_insert(dye);
                prop_assert!(reference > 0. && (dye / reference - 1.).abs() < 0.002);
            }
            let dir = tempfile::tempdir().unwrap();
            let mut seq = Sequence::new(
                &s,
                8,
                8,
                Output {
                    layers: Some(vec![Layer::Liquid]),
                    ..Default::default()
                },
            )
            .unwrap();
            let live = seq
                .capture(&mut s, Layer::Liquid, 8, Some(dir.path()))
                .unwrap()
                .unwrap();
            seq.seal(dir.path()).unwrap();
            let saved = Sequence::open(dir.path()).unwrap();
            let cached = saved.load(dir.path(), Layer::Liquid, 8).unwrap();
            let green = &cached
                .scalars
                .iter()
                .find(|c| c.0 == "mix_color_g")
                .unwrap()
                .1;
            prop_assert!(green.iter().any(|&c| c < 0.1) && green.iter().any(|&c| c > 0.9));
            prop_assert_eq!(live.scalars, cached.scalars);
        },
    )
    .property_id("P-FLUID-GPU-13")
    .title("V5: dye volume and optical coordinates survive band handoff and random access")
    .seed(0xBAF1_0013)
    .runs(5)
    .suppress_health_check(HealthCheck::TooSlow)
    .check();
}

#[tear_pbt::test]
fn p_fluid_v5_hydrostatic_column_and_dye_lots() {
    if !gpu_available() {
        return;
    }
    let _ctx = ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap();
    property(f32_in(1.2..=5.), |_, ratio| {
        let mut d = valid_domain(16, SolverMode::Liquid);
        d.resolution = [16, 16, 40];
        d.domain_min = [0.; 3];
        d.domain_max = [0.16, 0.16, 0.4];
        d.fps = 120.;
        d.liquid.surface_tension = 0.;
        d.liquid.whitewater.enabled = false;
        let mut s = FluidSession::new();
        s.init_domain(d).unwrap();
        for j in 0..2 {
            let mut e = valid_liquid_emitter();
            e.id = format!("layer{j}");
            e.initial_velocity = [0.; 3];
            let z = j as f32 * 0.16;
            e.shape = LiquidEmitterShape::Box {
                min: [0., 0., z],
                max: [0.16, 0.16, z + 0.16],
            };
            e.jitter = 0.;
            e.particles_per_cell = 1;
            e.phase = (j == 0).then_some(ba_fluid_gpu::PhaseConfig {
                rest_density: Some(1000. * ratio),
                ..Default::default()
            });
            s.add_emitter(e).unwrap();
        }
        for _ in 0..16 {
            s.step_frame().unwrap();
        }
        let p = s.read_particles().unwrap();
        prop_assert_eq!(
            p.iter().filter(|p| p.phase_fractions()[1] == 1.).count(),
            4096
        );
        prop_assert!(
            p.iter()
                .all(|p| p.vel_vol[..3].iter().all(|u| u.abs() < 1e-4))
        );
    })
    .property_id("P-FLUID-GPU-14")
    .title("At-rest pressure balances stable density layers without wall compression")
    .seed(0xBAF1_0014)
    .runs(4)
    .suppress_health_check(HealthCheck::TooSlow)
    .check();
}

/// A wall thinner than one pressure voxel must constrain the whole optical
/// support. Vary the sub-cell position so a lucky centre sample cannot pass.
#[tear_pbt::test]
fn p_fluid_v54_glass_support() {
    glass_support(false);
}

#[tear_pbt::test(profile = "pr")]
fn p_fluid_v6_glass_support() {
    glass_support(true);
}

fn glass_support(v6: bool) {
    use ba_fluid_gpu::{
        LiquidRecipe,
        sequence::{Layer, Output, Sequence},
    };
    let blood = LiquidRecipe::from_preset(LiquidPreset::ArterialBlood);
    assert!(!blood.physics.uses_foam() && blood.physics.uses_whitewater());
    if !gpu_available() {
        return;
    }
    let _ctx = ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap();
    property(f32_in(0.112..=0.122), |_, wall| {
        let mut d = valid_domain(20, SolverMode::Liquid);
        d.liquid.v6 = v6;
        d.domain_min = [0.; 3];
        d.domain_max = [0.2; 3];
        d.fps = 100.;
        d.liquid.narrow_band = Some(true);
        d.liquid.whitewater.max_particles = 4096;
        d.liquid.foam.nucleation_rate = 24.;
        d.liquid.foam.bubble_radius_mm = 2.;
        let halo = 3. * d.liquid.foam.voxel_pitch(d.voxel_size());
        let mut s = FluidSession::new();
        s.init_domain(d).unwrap();
        s.add_obstacle(serde_json::from_value(serde_json::json!({
            "id":"pane","shape":{"Box":{"center":[wall,0.1,0.1],"half_extents":[0.0001,0.1,0.1]}},
            "linear_velocity":[0,0,0],"angular_velocity":[0,0,0],"sticky":true,"enabled":true
        })).unwrap()).unwrap();
        let mut e = valid_liquid_emitter();
        e.shape = LiquidEmitterShape::Box {
            min: [0.03, 0.04, 0.01],
            max: [0.085, 0.14, 0.07],
        };
        e.initial_velocity = [3.5, 0., 0.];
        e.continuous = false;
        e.start_frame = 0;
        s.add_emitter(e).unwrap();
        let mut seq = Sequence::new(
            &s,
            1,
            12,
            Output {
                layers: Some(vec![Layer::Spray]),
                ..Default::default()
            },
        )
        .unwrap();
        let root = tempfile::tempdir().unwrap();
        let mut visible = 0;
        let mut closest = f32::INFINITY;
        for f in 1..=12 {
            s.step_frame().unwrap();
            let live = s.read_particles().unwrap();
            prop_assert!(!live.is_empty() && live.iter().all(|p| p.pos_mass[0] < wall - 0.0001));
            if v6 {
                let surface = s.extract_mesh().unwrap();
                prop_assert!(
                    !surface.is_empty() && !surface.vertex_overflow && !surface.triangle_overflow
                );
                for p in &surface.positions {
                    let gap = wall - 0.0001 - p[0];
                    prop_assert!(gap >= 0., "frame {f}, pane {wall}, primary vertex {p:?}");
                    closest = closest.min(gap);
                }
            }
            let view = seq
                .capture(&mut s, Layer::Spray, f, Some(root.path()))
                .unwrap()
                .unwrap();
            let column = |name| &view.scalars.iter().find(|c| c.0 == name).unwrap().1;
            let film = column("film_radius");
            let fog = column("fog_radius");
            for (i, p) in view.mesh.positions.iter().enumerate() {
                let gap = wall - 0.0001 - p[0];
                prop_assert!(film[i] <= gap && (fog[i] == 0. || fog[i] + halo <= gap));
                visible += usize::from(fog[i] > 0.);
            }
        }
        prop_assert!(visible > 0);
        if v6 {
            prop_assert!(closest < 0.01);
        }
        seq.seal(root.path()).unwrap();
        let seek = Sequence::open(root.path()).unwrap();
        seek.verify(root.path(), None).unwrap();
        prop_assert!(
            !seek
                .load(root.path(), Layer::Spray, 8)
                .unwrap()
                .mesh
                .positions
                .is_empty()
        );
    })
    .property_id(if v6 {
        "P-FLUID-GPU-15-V6"
    } else {
        "P-FLUID-GPU-15"
    })
    .title("Sub-cell pane contains FLIP, primary surface, film and OpenVDB support")
    .seed(0xBAF1_0015)
    .runs(if v6 { 32 } else { 4 })
    .suppress_health_check(HealthCheck::TooSlow)
    .check();
}

/// Measure the marginal allocation, not wall time or the cache's 48-byte ABI.
/// Blood retains ballistic spray even when the froth layer is disabled.
#[tear_pbt::test(profile = "pr")]
fn layered_foam() {
    use ba_fluid_gpu::LiquidRecipe;
    use serde_json::json;
    property(r#gen::tuple((r#gen::u32_range(128..=65536),f32_in(0.0..=1.0))),|_,(cap,clumping)|{
        for preset in LiquidPreset::ALL {
            let base=LiquidRecipe::from_preset(preset);
            let patched=LiquidRecipe::resolve(None,json!({"preset":preset,"foam":{"clumping":clumping},"meshing":{"surface_scale":2}})).unwrap();
            let mut expected=base;
            expected.physics.foam.clumping=clumping;
            expected.meshing.surface_scale=2;
            prop_assert_eq!(patched,expected);
            let mut d=valid_domain(24,SolverMode::Liquid);
            LiquidRecipe::resolve(Some(patched),json!({"foam":false,"whitewater":{"enabled":true,"max_particles":cap}})).unwrap().apply(&mut d);
            prop_assert!(!d.liquid.uses_foam());
            prop_assert_eq!(d.liquid.foam.clumping,clumping);
            let off=d.estimate_vram_bytes();
            d.liquid.whitewater.enabled=false;
            let bare=d.estimate_vram_bytes();
            let packed=24*u64::from(cap);
            prop_assert_eq!(off-bare,if preset==LiquidPreset::ArterialBlood {packed}else{0});
            d.liquid.whitewater.enabled=true;
            d.liquid.foam.enabled=true;
            prop_assert!(d.liquid.uses_foam());
            prop_assert_eq!(d.estimate_vram_bytes()-bare,packed);
        }
        prop_assert!(LiquidRecipe::resolve(None,json!({"foam":{"clumping":1.1}})).is_err());
    }).runs(8).example((4096,0.)).property_id("P-FLUID-FOAM").seed(0x0510_0245).check();
}

#[tear_pbt::test(profile = "pr")]
fn lake_reset() {
    use ba_fluid_gpu::{
        bench_scene::{ScenarioPreset, build_scenario},
        shallow_water::ShallowWaterConfig,
    };
    if !gpu_available() {
        return;
    }
    let _ctx = ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap();
    property(r#gen::u32_range(4..=15), |_, start| {
        let mut domain = valid_domain(16, SolverMode::Liquid);
        domain.fps = 60.;
        domain.liquid.narrow_band = Some(true);
        domain.liquid.whitewater.enabled = false;
        let mut session = FluidSession::new();
        session.init_domain(domain).unwrap();
        session
            .attach_shallow_water(ShallowWaterConfig {
                resolution: [64; 2],
                ..Default::default()
            })
            .unwrap();
        let mut source = build_scenario(ScenarioPreset::BloodSpray, [16; 3], 10000)
            .liquid_emitters
            .remove(0);
        source.start_frame = start;
        source.end_frame = Some(start + 2);
        source.shape = LiquidEmitterShape::Sphere {
            center: [0.; 3],
            radius: 0.2,
        };
        session.add_emitter(source.clone()).unwrap();
        let crest = |s: &mut FluidSession| {
            s.step_frame()
                .unwrap()
                .shallow_water
                .unwrap()
                .max_wave_amplitude_m
        };
        prop_assert!(crest(&mut session) < 1e-6);
        session.clear_emitters();
        source.start_frame = 0;
        session.add_emitter(source).unwrap();
        session.reset().unwrap();
        let first = crest(&mut session);
        prop_assert!(first > 0.01);
        crest(&mut session);
        session.reset().unwrap();
        prop_assert!(session.band_summary().is_none());
        prop_assert_eq!(crest(&mut session), first);
    })
    .runs(2)
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-FLUID-RESET")
    .seed(0x0510_0247)
    .check();
}

/// A delayed start, oblique velocity and fractional lots distinguish
/// integrated nozzle flux from speed-based or per-tick rounding.
#[tear_pbt::test(profile = "pr")]
fn metered_jet_flux() {
    use ba_fluid_gpu::LiquidRecipe;
    use serde_json::json;
    property(r#gen::u32_range(60..=300), |_, hz| {
        let mut d = valid_domain(24, SolverMode::Liquid);
        d.fps = hz as f32;
        let mut jet = valid_liquid_emitter();
        jet.shape = LiquidEmitterShape::Jet {
            origin: [0.; 3],
            direction: [0., 0., 1.],
            radius: 0.08,
        };
        jet.initial_velocity = [0.45, 0., 0.65];
        jet.continuous = true;
        jet.start_frame = 7;
        jet.end_frame = None;
        jet.particles_per_cell = 4;
        let base = LiquidRecipe::resolve(None, json!({"preset":"water","foam":false})).unwrap();
        prop_assert!(!base.physics.metered_inlet);
        prop_assert!(
            serde_json::to_value(base.physics)
                .unwrap()
                .get("metered_inlet")
                .is_none()
        );
        base.clone().apply(&mut d);
        let bytes = d.estimate_vram_bytes();
        LiquidRecipe::resolve(Some(base), json!({"metered_inlet":true}))
            .unwrap()
            .apply(&mut d);
        prop_assert_eq!(d.estimate_vram_bytes(), bytes);
        prop_assert!(!d.liquid.uses_whitewater());
        let lot = f64::from(d.voxel_size()).powi(3) / 4.;
        let flux = std::f64::consts::PI * 0.08_f64.powi(2) * 0.65;
        let mut volume = 0.;
        for tick in 0..hz {
            let p = jet.emit_particles(&d, 7 + tick, 42, 100).unwrap();
            volume += p.iter().map(|v| f64::from(v.vel_vol[3])).sum::<f64>();
            let expected = flux * f64::from(tick + 1) / f64::from(hz);
            prop_assert!((volume - expected).abs() <= 0.501 * lot);
        }
        jet.initial_velocity[2] = -0.65;
        prop_assert!(jet.emit_particles(&d, 7, 42, 100).unwrap().is_empty());
    })
    .runs(16)
    .property_id("P-FLUID-METERED-JET")
    .seed(0x0570_0001)
    .check();
}

#[tear_pbt::test(profile = "pr")]
fn spray_wall_volume() {
    use ba_fluid_gpu::sequence::droplet_axes;
    let cases = r#gen::tuple((f32_in(0.00001..=0.005), f32_in(1.0..=6.), f32_in(0.0..=14.)));
    property(cases, |_, (radius, clearance, speed)| {
        let limit = radius * clearance;
        let [x, y, z] = droplet_axes(radius, 0., speed, limit);
        prop_assert!(x > 0. && x == y && x <= z && z <= limit);
        prop_assert!((x * y * z / radius.powi(3) - 1.).abs() < 1e-6);
        if speed > 6. && clearance > 1.1 {
            prop_assert!(z > radius);
        }
    })
    .example((0.0003, 1.5, 9.))
    .runs(64)
    .property_id("P-FLUID-SPRAY-VOLUME")
    .seed(0x0570_0009)
    .check();
}

/// Both cell centres stay in liquid. Only the intervening face is solid.
/// The open control must exchange pigment on this exact matching tick.
#[tear_pbt::test(profile = "pr")]
fn sealed_dye_transport() {
    if !gpu_available() {
        return;
    }
    let _ctx = ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap();
    let chamber = |half_width: f32| {
        let mut d = valid_domain(16, SolverMode::Liquid);
        d.domain_min = [0.; 3];
        d.domain_max = [0.16; 3];
        d.gravity = [0.; 3];
        d.fps = 100.;
        d.liquid.whitewater.enabled = false;
        d.liquid.enable_morton_sort = false;
        d.liquid.mixing_rate = 10.;
        d.liquid.viscosity_iters = 0;
        d.liquid.pressure_iters = 0;
        d.liquid.surface_tension = 0.;
        let mut s = FluidSession::new();
        s.init_domain(d).unwrap();
        for (i, x) in [0.04, 0.05].into_iter().enumerate() {
            let mut e = valid_liquid_emitter();
            e.id = i.to_string();
            e.shape = LiquidEmitterShape::Box {
                min: [x, 0.06, 0.06],
                max: [x + 0.01, 0.07, 0.07],
            };
            e.initial_velocity = [0.; 3];
            e.jitter = 0.;
            if i == 1 {
                e.phase =
                    Some(serde_json::from_value(serde_json::json!({"color":[1,1,0]})).unwrap());
            }
            s.add_emitter(e).unwrap();
        }
        if half_width > 0. {
            let pane = serde_json::json!({
                "id":"pane","shape":{"Box":{"center":[0.05,0.08,0.08],"half_extents":[half_width,0.08,0.08]}},
                "linear_velocity":[0,0,0],"angular_velocity":[0,0,0],"sticky":false,"enabled":true
            });
            s.add_obstacle(serde_json::from_value(pane).unwrap())
                .unwrap();
        }
        s.step_frame().unwrap();
        let p = s.read_particles().unwrap();
        assert_eq!(p.len(), 2);
        [p[0].phase_fractions()[1], p[1].phase_fractions()[1]]
    };
    let open = chamber(0.);
    assert!(open[0] > 0. && open[1] < 1.);
    property(f32_in(0.0002..=0.002), |_, half_width| {
        prop_assert_eq!(chamber(half_width), [0., 1.]);
    })
    .runs(4)
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-FLUID-SEALED-DYE")
    .seed(0x0570_0004)
    .check();
}

#[tear_pbt::test(profile = "pr")]
fn fine_surface_resource_boundary() {
    use ba_fluid_gpu::config::SurfaceFallback;
    property(r#gen::u32_range(40..=212), |_, side| {
        let mut d = DomainConfig {
            resolution: [side, side - 3, side + 1],
            ..Default::default()
        };
        d.memory_budget.max_vram_bytes = u64::MAX;
        let tiles: u64 = d
            .resolution
            .into_iter()
            .map(|n| u64::from(n.div_ceil(4)))
            .product();
        let scratch = (tiles + 1) * 8192 + (2 * tiles + 1) * 4;
        let total = d.estimate_vram_bytes();
        d.memory_budget.max_vram_bytes = total;
        prop_assert_eq!(d.surface_fallback(scratch, scratch), None);
        d.memory_budget.max_vram_bytes -= 1;
        let budget = d.surface_fallback(scratch, scratch).unwrap();
        prop_assert!(matches!(budget, SurfaceFallback::Budget { .. }));
        prop_assert!(budget.fix_hint().contains("max_vram_bytes"));
        for (a, b, field) in [
            (scratch - 1, scratch, "max_storage_buffer_binding_size"),
            (scratch, scratch - 1, "max_buffer_size"),
        ] {
            let reason = d.surface_fallback(a, b).unwrap();
            prop_assert!(reason.to_string().contains(field));
            prop_assert!(reason.to_string().contains(&(scratch - 1).to_string()));
            prop_assert!(!reason.fix_hint().contains("max_vram_bytes"));
            d.memory_budget.max_vram_bytes = u64::MAX;
            prop_assert_eq!(d.surface_fallback(a, b), Some(reason));
        }
    })
    .property_id("P-FLUID-SURFACE-LIMIT")
    .check();
}

#[tear_pbt::test(profile = "pr")]
fn rigid_mesh_contact_frame() {
    use ba_fluid_gpu::collider::ColliderKeyframe;
    use glam::{Quat, Vec3};
    property(r#gen::u32_range(1..=999), |_, sample| {
        let t = sample as f32 / 1000.;
        let theta = 5.8 * t - 2.9;
        let shift = Vec3::new(t, -0.34, 0.1);
        let axis = Vec3::new(1., t, 0.3).normalize();
        let end = Quat::from_axis_angle(axis, theta);
        let pivot = Vec3::new(-0.2, 0.1, 0.3);
        let c = Collider {
            shape: ColliderShape::TriangleMesh(cube_mesh([-0.5; 3], 1.)),
            pivot: Some(pivot.to_array()),
            keyframes: vec![
                ColliderKeyframe {
                    frame: 0,
                    translation: [0.; 3],
                    rotation: Quat::IDENTITY.to_array(),
                },
                ColliderKeyframe {
                    frame: 10,
                    translation: shift.to_array(),
                    rotation: if sample % 2 == 0 { end } else { -end }.to_array(),
                },
            ],
            ..valid_obstacle()
        };
        prop_assert!(c.validate().is_ok());
        let frame = f64::from(sample) / 100.;
        let pose = c.pose(frame, 0.1);
        let q = Quat::from_axis_angle(axis, theta * t);
        let local = Vec3::new(0.65, 0.1, 0.);
        let r = q * (local - pivot);
        let world = pivot + t * shift + r;
        prop_assert!(pose.local(world).distance(local) < 1e-5);
        let (normal, d) = pose.evaluate(&c.shape, world);
        prop_assert!((d - 0.15).abs() < 1e-5);
        prop_assert!(normal.distance(q * Vec3::X) < 1e-5);
        let v = pose.velocity(world);
        prop_assert!(v.distance(shift + (theta * axis).cross(r)) < 1e-5);
        let at = |f| c.pose(f, 0.1).world(local);
        prop_assert!(v.distance((at(frame + 0.005) - at(frame - 0.005)) / 0.001) < 0.002);
        prop_assert!(at(10.).distance(at(10.01)) < 1e-5);
        prop_assert_eq!(c.pose(10.01, 0.1).velocity(world), Vec3::ZERO);
    })
    .property_id("P-FLUID-MESH-TWIST")
    .check();
}

mod v6 {
    use super::*;
    use ba_fluid_gpu::{
        gpu_context::GpuContext, liquid_solver::GpuLiquidSolver, measure_mgpcg_wave_residual,
        mesher::GpuMesher,
    };
    use glam::{DMat3, DVec3, Vec3};
    use std::sync::Arc;

    fn gpu() -> Option<Arc<GpuContext>> {
        if !gpu_available() {
            eprintln!("[P-FLUID-V6] no wgpu adapter; skipping GPU property");
            return None;
        }
        Some(GpuContext::acquire().unwrap())
    }

    fn domain() -> DomainConfig {
        let mut d = valid_domain(16, SolverMode::Liquid);
        d.liquid.v6 = true;
        d.domain_min = [0.; 3];
        d.domain_max = [0.16; 3];
        d.fps = 200.;
        d.gravity = [0.; 3];
        d.liquid.flip_ratio = 0.;
        d.liquid.enable_morton_sort = false;
        d.liquid.surface_tension = 0.;
        d.liquid.viscosity = 0.;
        d.liquid.viscosity_iters = 0;
        d.liquid.whitewater.enabled = false;
        d
    }

    fn block(d: &DomainConfig) -> Vec<GpuParticle> {
        let mut source = valid_liquid_emitter();
        source.shape = LiquidEmitterShape::Box {
            min: [0.04; 3],
            max: [0.12; 3],
        };
        source.jitter = 0.;
        source.particles_per_cell = 4;
        source.initial_velocity = [0.; 3];
        source.emit_particles(d, 0, 42, 4096).unwrap()
    }

    // A partial tank: a submerged sphere cuts wet cells, the upper phase
    // meets air, and the lower phase has a different hydrostatic gradient.
    // Start *moving* downwards to exclude the solver's at-rest head seed.
    // The rigid floor requires the projected vertical plug velocity to vanish.
    fn project_column(ratio: f32, radius: f32, offset: f32, budget: u32) {
        let mut d = domain();
        d.resolution = [12, 12, 29];
        d.domain_max = [0.12, 0.12, 0.29];
        d.liquid.pressure_iters = budget;
        d.liquid.max_particles = 30_000;
        let mut s = FluidSession::new();
        s.init_domain(d).unwrap();
        let mut solid = valid_obstacle();
        solid.sticky = false;
        solid.shape = ColliderShape::Sphere {
            center: [offset, 0.06, 0.06],
            radius,
        };
        s.add_obstacle(solid.clone()).unwrap();
        for i in 0..2 {
            let mut e = valid_liquid_emitter();
            e.id = format!("layer-{i}");
            let z = i as f32 * 0.12;
            e.shape = LiquidEmitterShape::Box {
                min: [0., 0., z],
                max: [0.12, 0.12, z + 0.12],
            };
            e.phase = (i == 0).then_some(ba_fluid_gpu::PhaseConfig {
                rest_density: Some(1000. * ratio),
                ..Default::default()
            });
            e.jitter = 0.;
            e.particles_per_cell = 8;
            e.initial_velocity = [0., 0., -0.5];
            s.add_emitter(e).unwrap();
        }
        let stats = s.step_frame().unwrap().liquid.unwrap();
        prop_assert!(s.is_mixed());
        prop_assert_eq!(stats.primary_speed_clamps, 0);
        prop_assert_eq!(stats.substeps, 1);
        let mut count = [0; 2];
        let mut kinetic = [0.; 2];
        let mut wet_cut = 0;
        for p in s.read_particles().unwrap() {
            let i = usize::from(p.phase_fractions()[1] > 0.5);
            count[i] += 1;
            kinetic[i] += Vec3::from_slice(&p.vel_vol).length_squared();
            let (_, distance) = solid.evaluate_sdf(Vec3::from_slice(&p.pos_mass).to_array());
            prop_assert!(distance >= 0.);
            wet_cut += usize::from(distance < 0.01);
        }
        prop_assert!(wet_cut > 100 && count[1] > 12000 && count[0] >= 13000);
        for i in 0..2 {
            let relative = (kinetic[i] / count[i] as f32).sqrt() / 0.5;
            prop_assert!(relative < 0.25, "ratio={ratio} layer={i}, rms/u={relative}");
        }
    }

    // Whole periods keep the normal velocity zero at both end walls, so
    // the same nonzero longitudinal mode is compatible with either gauge.
    #[tear_pbt::test(profile = "pr")]
    fn mgpcg_wave_residual() {
        let Some(ctx) = gpu() else { return };
        let waves = r#gen::tuple((
            r#gen::u32_range(12..=23),
            r#gen::u32_range(11..=19),
            r#gen::u32_range(13..=21),
            r#gen::bool(),
        ));
        let column = r#gen::tuple((
            f32_in(1.2..=4.),
            f32_in(0.019..=0.029),
            f32_in(0.05..=0.07),
            r#gen::u32_range(16..=30),
        ));
        property(
            r#gen::tuple((waves, column)),
            |cx, ((period, y, z, closed), (ratio, radius, offset, budget))| {
                cx.collect(if closed { "Neumann" } else { "open top" });
                let (initial, residual) =
                    measure_mgpcg_wave_residual(ctx.clone(), [period, y, z], period, 24, closed)
                        .unwrap();
                prop_assert!(initial.is_finite() && initial > 0.);
                prop_assert!(
                    residual >= 0. && residual / initial < 1e-4,
                    "L2 divergence {initial} -> {residual}, closed={closed}"
                );
                project_column(ratio, radius, offset, budget);
            },
        )
        .example(((17, 15, 19, true), (1.2, 0.019, 0.05, 16)))
        .example(((20, 17, 13, false), (4., 0.029, 0.07, 30)))
        .runs(32)
        .suppress_health_check(HealthCheck::TooSlow)
        .property_id("P-FLUID-V6-MGPCG")
        .seed(0xBAF6_0001)
        .check();
    }

    fn energy(particles: &[GpuParticle]) -> f64 {
        particles
            .iter()
            .map(|p| {
                let [u, v, w, _] = p.vel_vol;
                0.5 * f64::from(p.pos_mass[3])
                    * DVec3::from([u, v, w].map(f64::from)).length_squared()
            })
            .sum()
    }

    // Quadratic B-spline APIC represents both orbital motion and the
    // angular momentum of the affine field over a particle (variance dx²/4).
    fn momentum(particles: &[GpuParticle], dx: f32) -> (DVec3, DVec3) {
        let mut linear = DVec3::ZERO;
        let mut angular = DVec3::ZERO;
        for p in particles {
            let mass = f64::from(p.pos_mass[3]);
            let x = Vec3::from_slice(&p.pos_mass).as_dvec3() - DVec3::splat(0.08);
            let v = Vec3::from_slice(&p.vel_vol).as_dvec3();
            let curl = DVec3::from(
                [
                    p.c2_flags[1] - p.c1_age[2],
                    p.c0_wet[2] - p.c2_flags[0],
                    p.c1_age[0] - p.c0_wet[1],
                ]
                .map(f64::from),
            );
            linear += mass * v;
            angular += mass * (x.cross(v) + curl * f64::from(dx).powi(2) / 4.);
        }
        (linear, angular)
    }

    fn transfer(solver: &mut GpuLiquidSolver, seed: &[GpuParticle]) -> Vec<GpuParticle> {
        solver.reset().unwrap();
        solver.append_particles(seed).unwrap();
        let stats = solver.step_frame(0, 0., &[]).unwrap();
        prop_assert_eq!(stats.substeps, 1);
        prop_assert_eq!(stats.primary_speed_clamps, 0);
        prop_assert_eq!(stats.particle_count as usize, seed.len());
        solver.read_particles().unwrap()
    }

    // A transverse mode solves u_t = (mu/rho) u_yy. Compare one implicit
    // step to the analytic backward-Euler attenuation in the interior;
    // the zero-viscosity twin removes APIC transfer loss. Exclude pressure
    // impulses at the finite ends when testing stress in isolation.
    #[tear_pbt::test(profile = "pr")]
    fn implicit_shear_dissipation() {
        let Some(ctx) = gpu() else { return };
        let mut d = domain();
        d.liquid.pressure_iters = 0;
        d.liquid.viscosity_iters = 48;
        let dx = d.voxel_size();
        let mut source = valid_liquid_emitter();
        source.shape = LiquidEmitterShape::Box {
            min: [0.02; 3],
            max: [0.14; 3],
        };
        source.particles_per_cell = 8;
        source.jitter = 0.;
        let lattice = source.emit_particles(&d, 0, 42, 20_000).unwrap();
        let mut inviscid = GpuLiquidSolver::new(ctx.clone(), d.clone()).unwrap();
        let mut projected = [0., 10., 20., 30.].map(|viscosity| {
            let mut cfg = domain();
            cfg.liquid.viscosity_iters = 12;
            cfg.liquid.viscosity = viscosity;
            GpuLiquidSolver::new(ctx.clone(), cfg).unwrap()
        });
        property(
            r#gen::tuple((
                f32_in(10.0..=30.),
                r#gen::usize_range(0..=2),
                f32_in(-0.2..=0.2),
            )),
            |_, (mu, axis, phase)| {
                let mut seed = lattice.clone();
                let k = std::f32::consts::TAU / (6. * dx);
                let mode =
                    |p: &GpuParticle| (k * (p.pos_mass[(axis + 1) % 3] - 0.08) + phase).sin();
                for p in &mut seed {
                    p.vel_vol[..3].fill(0.);
                    p.vel_vol[axis] = 0.2 + mode(p);
                }
                let after = |solver: &mut GpuLiquidSolver| {
                    let live = transfer(solver, &seed);
                    let amplitude: f32 = seed
                        .iter()
                        .zip(&live)
                        .filter(|(p, _)| p.pos_mass[..3].iter().all(|x| (x - 0.08).abs() < 3. * dx))
                        .map(|(p, q)| mode(p) * (q.vel_vol[axis] - 0.2))
                        .sum();
                    (energy(&live), amplitude, momentum(&live, dx))
                };
                let initial = energy(&seed);
                let (control, a, _) = after(&mut inviscid);
                let mut cfg = d.clone();
                cfg.liquid.viscosity = mu;
                let mut solver = GpuLiquidSolver::new(ctx.clone(), cfg).unwrap();
                let (viscous, b, (p1, l1)) = after(&mut solver);
                prop_assert!(control > 0.01 * initial && control <= initial && a > 0.);
                prop_assert!(
                    viscous > 0. && viscous < 0.9 * control,
                    "initial={initial}, inviscid={control}, mu={mu}: {viscous}"
                );
                let expected = 1. / (1. + mu / d.liquid.rest_density * k * k * d.frame_dt());
                let (p0, l0) = momentum(&seed, dx);
                let dp = (p1 - p0).length() / p0.length();
                let dl = (l1 - l0).length() / l0.length();
                prop_assert!(
                    (b / a - expected).abs() < 0.03,
                    "mu={mu}, expected={expected}, measured={}",
                    b / a
                );
                prop_assert!(dp < 0.002 && dl < 0.01, "linear={dp}, angular={dl}");

                // Retain the shorter-wave regression with both projections
                // enabled, where free-surface pressure also removes energy.
                let mut patch = block(&d);
                for p in &mut patch {
                    let y = p.pos_mass[(axis + 1) % 3];
                    p.vel_vol[axis] = (std::f32::consts::TAU * y / 0.04 + phase).sin();
                }
                let initial = energy(&patch);
                let control = energy(&transfer(&mut projected[0], &patch));
                let index = (mu / 10.).round() as usize;
                let viscous = energy(&transfer(&mut projected[index], &patch));
                prop_assert!(control > 0.01 * initial && control <= initial);
                prop_assert!(viscous > 0. && viscous < 0.9 * control);
            },
        )
        .runs(32)
        .suppress_health_check(HealthCheck::TooSlow)
        .property_id("P-FLUID-V6-VISCOSITY")
        .seed(0xBAF6_0002)
        .check();
    }

    fn affine(p: &GpuParticle) -> DMat3 {
        let row = |[x, y, z, _]: [f32; 4]| DVec3::from([x, y, z].map(f64::from));
        // Both the Frobenius norm and determinant are invariant to transpose.
        DMat3::from_cols(row(p.c0_wet), row(p.c1_age), row(p.c2_flags))
    }

    fn check_affine(p: &GpuParticle, dt: f32) -> (f64, f64) {
        prop_assert!(p.pos_mass.iter().chain(&p.vel_vol).all(|v| v.is_finite()));
        let strain = affine(p) * f64::from(dt);
        let norm = strain
            .to_cols_array()
            .iter()
            .map(|x| x * x)
            .sum::<f64>()
            .sqrt();
        let det = strain.determinant();
        prop_assert!(
            norm <= 6.00006 && det.abs() <= 1.00001,
            "dt={dt}: ||dt C||={norm}, det(dt C)={det}"
        );
        (norm, det)
    }

    #[tear_pbt::test(profile = "pr")]
    fn apic_determinant() {
        let Some(ctx) = gpu() else { return };
        let mut d = domain();
        d.fps = 1000.;
        d.liquid.pressure_iters = 0;
        let mut legacy = d.clone();
        legacy.liquid.v6 = false;
        let mut control = GpuLiquidSolver::new(ctx.clone(), legacy).unwrap();
        let mut solver = GpuLiquidSolver::new(ctx.clone(), d.clone()).unwrap();
        // Intentionally exceed the advective CFL in an isolated transfer.
        // A single substep lets us exercise both limiter branches before
        // transport can scramble the manufactured velocity field.
        let mut stress = [60., 100., 240.].map(|fps| {
            let mut cfg = d.clone();
            cfg.fps = fps;
            cfg.max_substeps = 1;
            cfg.max_speed = 100.;
            GpuLiquidSolver::new(ctx.clone(), cfg).unwrap()
        });
        property(
            r#gen::tuple((
                f32_in(145.0..=185.),
                r#gen::bool(),
                r#gen::usize_range(0..=2),
            )),
            |_, (rate, reverse, index)| {
                let mut seed = block(&d);
                let sign = if reverse { -1. } else { 1. };
                // Full-rank, trace-free cyclic shear. No uploaded C.
                for p in &mut seed {
                    let [x, y, z, _] = p.pos_mass;
                    p.vel_vol[0] = rate * (y - 0.08);
                    p.vel_vol[1] = rate * (z - 0.08);
                    p.vel_vol[2] = sign * rate * (x - 0.08);
                }
                control.reset().unwrap();
                control.append_particles(&seed).unwrap();
                control.step_frame(0, 0., &[]).unwrap();
                prop_assert!(
                    control
                        .read_particles()
                        .unwrap()
                        .iter()
                        .any(|p| affine(p).determinant().abs() > 1e6)
                );
                solver.reset().unwrap();
                solver.append_particles(&seed).unwrap();
                for frame in 0..4 {
                    let stats = solver
                        .step_frame(frame, frame as f32 * d.frame_dt(), &[])
                        .unwrap();
                    prop_assert_eq!(stats.primary_speed_clamps, 0);
                    let live = solver.read_particles().unwrap();
                    prop_assert_eq!(live.len(), seed.len());
                    for p in &live {
                        check_affine(p, d.frame_dt() / stats.substeps as f32);
                    }
                    if frame == 0 {
                        prop_assert!(
                            live.iter()
                                .any(|p| affine(p).determinant() * f64::from(sign) > 1e6)
                        );
                    }
                }
                let s = &mut stress[index];
                let dt = s.config().frame_dt();
                for rank_one in [false, true] {
                    let mut markers = Vec::new();
                    for i in -2..=2 {
                        for j in -2..=2 {
                            for k in -2..=2 {
                                let dx = d.voxel_size();
                                let [x, y, z] = [i, j, k].map(|n| n as f32 * dx);
                                let a = rate / 100. / dt;
                                let velocity = if rank_one {
                                    [a * (5. * y + sign * 2. * z), 0., 0.]
                                } else {
                                    [a * y, a * z, sign * a * x]
                                };
                                let volume = dx.powi(3) / 8.;
                                markers.push(GpuParticle {
                                    pos_mass: [0.08 + x, 0.08 + y, 0.08 + z, 1000. * volume],
                                    vel_vol: Vec3::from(velocity).extend(volume).to_array(),
                                    c2_flags: [0., 0., 0., f32::from_bits(1)],
                                    ..Default::default()
                                });
                            }
                        }
                    }
                    let live = transfer(s, &markers);
                    prop_assert_eq!(live.len(), markers.len());
                    for p in &live {
                        check_affine(p, dt);
                    }
                    let center = &live[markers.len() / 2];
                    let (norm, det) = check_affine(center, dt);
                    if rank_one {
                        prop_assert!(norm > 5.99 && det.abs() < 1e-5, "dt={dt}, norm={norm}");
                        prop_assert!(
                            (center.c0_wet[1] / center.c0_wet[2] - sign * 2.5).abs() < 0.01
                        );
                    } else {
                        prop_assert!(det * f64::from(sign) > 0.999, "dt={dt}, det={det}");
                    }
                }
            },
        )
        .example((165., true, 0))
        .example((165., false, 2))
        .runs(32)
        .suppress_health_check(HealthCheck::TooSlow)
        .property_id("P-FLUID-V6-APIC")
        .seed(0xBAF6_0003)
        .check();
    }

    #[tear_pbt::test(profile = "pr")]
    fn sparse_surface_parity() {
        let Some(ctx) = gpu() else { return };
        let mut sparse = domain();
        sparse.resolution = [27, 19, 17];
        sparse.domain_max = [0.27, 0.19, 0.17];
        sparse.meshing.surface_scale = 2;
        // Match pitch and the half-pitch kernel's saturated 3-voxel
        // support. Seed on the fine grid to stay below both mass caps.
        let mut dense = sparse.clone();
        dense.resolution = sparse.resolution.map(|n| 2 * n);
        dense.meshing.surface_scale = 1;
        dense.meshing.particle_radius_voxels = 3.;
        let dx = dense.voxel_size();
        let mut solver = GpuLiquidSolver::new(ctx.clone(), sparse.clone()).unwrap();
        let mut meshers = [1, 2, 3].map(|smooth| {
            let make = |mut d: DomainConfig| {
                d.meshing.sdf_smoothing_iters = smooth;
                let scale = d.meshing.surface_scale;
                let mesher = GpuMesher::new(ctx.clone(), d).unwrap();
                assert_eq!(mesher.config().meshing.surface_scale, scale);
                mesher
            };
            (make(dense.clone()), make(sparse.clone()))
        });
        property(
            r#gen::tuple((
                f32_in(-0.004..=0.004),
                r#gen::usize_range(0..=2),
                f32_in(0.022..=0.03),
            )),
            |_, (shift, index, radius)| {
                let (fine, paged) = &mut meshers[index];
                let mut history = Vec::new();
                // Vacate the original pages, change population and then
                // revisit them, all on the same pair of allocations.
                for (page, r) in [(2, 0.032), (5, radius), (2, 0.032)] {
                    let mut source = valid_liquid_emitter();
                    let seam_x = page as f32 * 8.;
                    source.shape = LiquidEmitterShape::Sphere {
                        center: [seam_x * dx + shift, 0.08 - shift, 0.08],
                        radius: r,
                    };
                    source.particles_per_cell = 2;
                    let seed = source.emit_particles(&dense, 0, 42, 4096).unwrap();
                    solver.reset().unwrap();
                    let n = solver.append_particles(&seed).unwrap();
                    let extract = |mesher: &mut GpuMesher| {
                        let mesh = mesher.extract(solver.particle_buffer(), n).unwrap();
                        prop_assert!(!mesh.vertex_overflow && !mesh.triangle_overflow);
                        prop_assert!(mesh.triangle_count() > 100 && mesh.signed_volume() > 0.);
                        prop_assert_eq!(mesh.open_boundary_stats(), (0, 0));
                        mesh
                    };
                    let reference = extract(fine);
                    let tiled = extract(paged);
                    history.push((
                        tiled.active_cells,
                        tiled.triangle_count(),
                        tiled.vertex_count(),
                    ));
                    prop_assert_eq!(tiled.active_cells, reference.active_cells);
                    prop_assert_eq!(tiled.triangle_count(), reference.triangle_count());
                    prop_assert_eq!(tiled.vertex_count(), reference.vertex_count());
                    prop_assert!(
                        (tiled.signed_volume() / reference.signed_volume() - 1.).abs() < 1e-4
                    );
                    // Atomic MC emission can reorder vertices. Check local geometry
                    // and normal direction at each crossed page seam, independent of IDs.
                    let mut crossed = [false; 3];
                    for (&pos, &normal) in reference.positions.iter().zip(&reference.normals) {
                        let seam: [bool; 3] = std::array::from_fn(|i| {
                            (pos[i] / dx - [seam_x, 16., 16.][i]).abs() < 0.5
                        });
                        if !seam.contains(&true) {
                            continue;
                        }
                        for i in 0..3 {
                            crossed[i] |= seam[i];
                        }
                        prop_assert!(
                            tiled.positions.iter().zip(&tiled.normals).any(|(&q, &n)| {
                                Vec3::from(pos).distance_squared(Vec3::from(q))
                                    < (0.01 * dx).powi(2)
                                    && Vec3::from(normal).dot(Vec3::from(n)) > 0.999
                            }),
                            "missing seam sample {pos:?}, normal {normal:?}"
                        );
                    }
                    prop_assert_eq!(crossed, [true; 3]);
                }
                prop_assert_eq!(history[0], history[2]);
                prop_assert!(history[1] != history[0]);
            },
        )
        .runs(32)
        .suppress_health_check(HealthCheck::TooSlow)
        .property_id("P-FLUID-V6-SPARSE")
        .seed(0xBAF6_0004)
        .check();
    }

    #[tear_pbt::test(profile = "pr")]
    fn foam_off() {
        let Some(ctx) = gpu() else { return };
        let make = |preset, master, foam, cap| {
            let mut d = domain();
            d.gravity[2] = -9.81;
            d.liquid = LiquidConfig {
                v6: true,
                max_particles: 4096,
                enable_morton_sort: false,
                ..LiquidConfig::from_preset(preset)
            };
            d.liquid.whitewater.enabled = master;
            d.liquid.whitewater.max_particles = cap;
            if preset == LiquidPreset::ArterialBlood {
                d.liquid.whitewater.air_shear = Some(ba_fluid_gpu::config::AirShearConfig {
                    weber: 0.25,
                    rate: 200.,
                    ..Default::default()
                });
            }
            d.liquid.foam.enabled = foam;
            d.liquid.foam.nucleation_rate = 300.;
            d.liquid.foam.clumping = 1.;
            GpuLiquidSolver::new(ctx.clone(), d).unwrap()
        };
        // Include an odd capacity as well as both ends of the range.
        let mut pools = [1024, 3079, 8192].map(|cap| {
            [LiquidPreset::Water, LiquidPreset::ArterialBlood].map(|preset| {
                [
                    make(preset, false, true, cap),
                    make(preset, true, false, cap),
                    make(preset, true, true, cap),
                ]
            })
        });
        property(
            r#gen::tuple((
                r#gen::usize_range(0..=2),
                f32_in(2.8..=4.),
                r#gen::usize_range(0..=2),
            )),
            |_, (index, speed, axis)| {
                let run = |solver: &mut GpuLiquidSolver, cellular: bool| {
                    let mut seed = block(solver.config());
                    let dt = solver.config().frame_dt();
                    // Exercise the legacy blood spray exception under shear.
                    // V6 foam-off must suppress even ballistic births. Water
                    // moves as a plug, below the mechanical spray threshold.
                    let blood = solver.config().liquid.preset == LiquidPreset::ArterialBlood;
                    for p in &mut seed {
                        p.vel_vol[axis] = if !blood {
                            0.1 * speed
                        } else if p.pos_mass[(axis + 1) % 3] < 0.08 {
                            -speed
                        } else {
                            speed
                        };
                    }
                    let bytes = solver.cellular_foam_bytes();
                    prop_assert_eq!(bytes > 0, cellular);
                    solver.reset().unwrap();
                    solver.append_particles(&seed).unwrap();
                    let mut spawned = 0;
                    for frame in 0..3 {
                        let stats = solver.step_frame(frame, frame as f32 * dt, &[]).unwrap();
                        prop_assert_eq!(stats.primary_speed_clamps, 0);
                        prop_assert_eq!(stats.particle_count as usize, seed.len());
                        prop_assert_eq!(solver.cellular_foam_bytes(), bytes);
                        spawned += stats.whitewater_count;
                        if !cellular {
                            prop_assert_eq!(stats.whitewater_rejected, 0);
                            prop_assert!(solver.read_whitewater().unwrap().is_empty());
                        }
                    }
                    let drops = solver.read_whitewater().unwrap();
                    prop_assert_eq!(spawned > 0, cellular);
                    prop_assert_eq!(!drops.is_empty(), cellular);
                    if cellular {
                        prop_assert!(drops.iter().any(|p| matches!(p.vel_kind[3], 1.0 | 2.0)));
                    }
                    let resident = solver.last_stats().resident_bytes;
                    solver.reset().unwrap();
                    prop_assert_eq!(solver.cellular_foam_bytes(), bytes);
                    prop_assert!(solver.read_whitewater().unwrap().is_empty());
                    resident
                };
                for [bare, off, on] in &mut pools[index] {
                    let resident = run(bare, false);
                    prop_assert_eq!(run(off, false), resident);
                    prop_assert!(run(on, true) > resident);
                }
            },
        )
        .runs(32)
        .suppress_health_check(HealthCheck::TooSlow)
        .property_id("P-FLUID-V6-FOAM")
        .seed(0xBAF6_0005)
        .check();
    }

    // A liquid bridge with a sinusoidal radius and no initial velocity.
    // Work in its material frame, not grid slices. At kR = 2π/10 < 1
    // capillarity should amplify the perturbation and empty the central
    // neck. The two outer wavelengths buffer the measurement from the caps.
    #[tear_pbt::test(profile = "pr")]
    fn rayleigh_plateau_oblique_bridge() {
        let Some(ctx) = gpu() else { return };
        const DX: f32 = 0.0005;
        const K: f32 = std::f32::consts::TAU / 30.;
        let mut d = domain();
        d.resolution = [96, 24, 24];
        d.domain_max = d.resolution.map(|n| n as f32 * DX);
        d.fps = 1000.;
        d.min_substeps = 2;
        d.liquid.max_particles = 24_000;
        d.liquid.surface_tension = 0.072;
        d.liquid.flip_ratio = 0.82;
        let center = Vec3::from(d.domain_max) * 0.5;
        let mut mesher = GpuMesher::new(ctx.clone(), d.clone()).unwrap();
        let mut solver = GpuLiquidSolver::new(ctx, d).unwrap();

        let pi = std::f32::consts::PI;
        property(
            r#gen::tuple((f32_in(0.28..=0.36), f32_in(0.06..=0.12), f32_in(-pi..=pi))),
            |_, (epsilon, slope, angle)| {
                let axis = Vec3::new(1., slope * angle.cos(), slope * angle.sin()).normalize();
                let u = axis.cross(Vec3::Z).normalize();
                let v = axis.cross(u);
                let mut seed = Vec::new();
                for i in -90..90 {
                    let x = (i as f32 + 0.5) * 0.5;
                    let stretch = 1. - epsilon * (K * x).cos();
                    // Include the cross-section Jacobian to preserve density.
                    let volume = (DX * 0.5).powi(3) * stretch * stretch;
                    for j in -6..6 {
                        for l in -6..6 {
                            let y = (j as f32 + 0.5) * 0.5;
                            let z = (l as f32 + 0.5) * 0.5;
                            if y * y + z * z > 9. {
                                continue;
                            }
                            let pos = center + DX * (axis * x + stretch * (u * y + v * z));
                            seed.push(GpuParticle {
                                pos_mass: pos.extend(1000. * volume).to_array(),
                                vel_vol: [0., 0., 0., volume],
                                c2_flags: [0., 0., 0., f32::from_bits(1)],
                                ..Default::default()
                            });
                        }
                    }
                }
                let measure = |particles: &[GpuParticle]| {
                    let mut wave = 0.;
                    let mut mass = 0.;
                    let mut lobes = [0.; 2];
                    for p in particles {
                        let x = (Vec3::from_slice(&p.pos_mass) - center).dot(axis) / DX;
                        prop_assert!(x.is_finite());
                        if x.abs() <= 15. {
                            mass += p.pos_mass[3];
                            wave -= p.pos_mass[3] * (K * x).cos();
                        }
                        if (8.0..=22.).contains(&x.abs()) {
                            lobes[usize::from(x > 0.)] += p.pos_mass[3];
                        }
                    }
                    (wave / mass, lobes)
                };
                // Project complete triangles, not just vertices or bin centres:
                // a nonempty gap here separates the reconstructed liquid even
                // when isolated spray markers cross the neck.
                let mut gap = |s: &GpuLiquidSolver| {
                    let mesh = mesher
                        .extract(s.particle_buffer(), s.particle_count())
                        .unwrap();
                    prop_assert!(
                        !mesh.is_empty() && !mesh.vertex_overflow && !mesh.triangle_overflow
                    );
                    let mut spans = Vec::new();
                    let mut sides = [false; 2];
                    for tri in mesh.indices.as_chunks::<3>().0 {
                        let x = tri.map(|i| {
                            (Vec3::from(mesh.positions[i as usize]) - center).dot(axis) / DX
                        });
                        let lo = x[0].min(x[1]).min(x[2]);
                        let hi = x[0].max(x[1]).max(x[2]);
                        sides[0] |= lo < -12.;
                        sides[1] |= hi > 12.;
                        if hi >= -8. && lo <= 8. {
                            spans.push((lo, hi));
                        }
                    }
                    prop_assert_eq!(sides, [true, true]);
                    spans.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                    let mut end = -8f32;
                    let mut width = 0f32;
                    for (lo, hi) in spans {
                        width = width.max(lo - end);
                        end = end.max(hi);
                    }
                    width.max(8. - end)
                };
                let (initial, lobes) = measure(&seed);
                // The volume signal is proportional to (1-ε cos(kx))².
                let expected = epsilon / (1. + 0.5 * epsilon * epsilon);
                prop_assert!((initial - expected).abs() < 0.001);
                solver.reset().unwrap();
                solver.append_particles(&seed).unwrap();
                prop_assert_eq!(gap(&solver), 0.);
                let mut pinched = false;
                let mut peak = initial;
                for frame in 1..=96 {
                    let stats = solver
                        .step_frame(frame - 1, (frame - 1) as f32 / 1000., &[])
                        .unwrap();
                    prop_assert_eq!(stats.primary_speed_clamps, 0);
                    prop_assert_eq!(stats.particle_count as usize, seed.len());
                    if frame < 24 || frame % 8 != 0 {
                        continue;
                    }
                    let (wave, mass) = measure(&solver.read_particles().unwrap());
                    if gap(&solver) > 2. {
                        prop_assert!(
                            peak > 1.25 * initial,
                            "mode {initial} -> {peak} before pinch at {frame}"
                        );
                        for i in 0..2 {
                            prop_assert!(mass[i] > 0.5 * lobes[i]);
                        }
                        pinched = true;
                        break;
                    }
                    peak = peak.max(wave);
                }
                prop_assert!(
                    pinched,
                    "no two-cell vacuum gap between the surviving lobes"
                );
            },
        )
        .runs(32)
        .suppress_health_check(HealthCheck::TooSlow)
        .property_id("P-FLUID-V6-RAYLEIGH-PLATEAU")
        .seed(0xBAF6_0006)
        .check();
    }
}

#[test]
fn bounded_carreau_and_newtonian_limit() {
    let case = r#gen::tuple((
        f32_in(0.0..=1e7),
        f32_in(0.0..=1e7),
        f32_in(0.1..=1.),
        f32_in(0.0001..=1.),
        f32_in(1.01..=100.),
        f32_in(0.001..=10.),
    ));
    property(case, |_, (a, b, n, inf, ratio, seconds)| {
        let zero = inf * ratio;
        let mut liquid = LiquidConfig::from_preset(LiquidPreset::Water);
        liquid.viscosity_zero = Some(zero);
        liquid.viscosity_inf = Some(inf);
        liquid.relaxation_s = seconds;
        liquid.shear_thinning_index = n;
        let mut previous = zero;
        let mut rates = [
            0.,
            0.1 / seconds,
            1. / seconds,
            10. / seconds,
            a.min(b),
            a.max(b),
            1e7,
            f32::MAX,
        ];
        rates.sort_by(f32::total_cmp);
        for rate in rates {
            let mu = liquid.shear_viscosity(rate);
            prop_assert!(mu.is_finite() && (inf..=zero).contains(&mu));
            let x = f64::from(seconds) * f64::from(rate);
            let reference = f64::from(inf)
                + f64::from(zero - inf) * (1. + x * x).powf((f64::from(n) - 1.) / 2.);
            if rate <= 1e7 {
                prop_assert!((mu - reference as f32).abs() <= 2e-6 * zero);
            }
            prop_assert!(mu <= previous);
            previous = mu;
        }
        liquid.viscosity_zero = None;
        liquid.shear_thinning_index = 1.;
        prop_assert_eq!(
            liquid.shear_viscosity(a).to_bits(),
            liquid.viscosity.to_bits()
        );
        liquid.viscosity_zero = Some(inf * 0.5);
        prop_assert_eq!(liquid.shear_viscosity(b), liquid.viscosity);
        liquid.viscosity_zero = Some(zero);
        liquid.relaxation_s = 0.;
        prop_assert_eq!(liquid.shear_viscosity(b), liquid.viscosity);
    })
    .property_id("P-FLUID-GPU-16")
    .title("Bounded shear thinning and inactive limits")
    .seed(0xBAF1_0007)
    .check();
}

#[test]
fn optical_manifest_compatibility() {
    use ba_fluid_gpu::materials::BeerLambertLiquidShader;
    // Frozen directly from a dev sequence. Field order and omission
    // matter: the manifest hashes reserialized bytes, not a JSON value.
    let legacy = r#"{"name":"arterial_blood","base_color":[1.0,1.0,1.0,1.0],"ior":1.37,"roughness":0.023,"transmission_weight":1.0,"coat_weight":0.72,"coat_roughness":0.015,"volume_absorption_color":[0.99354523,0.078796625,0.0],"volume_absorption_density":1899.37,"volume_scatter_color":[0.94,0.014,0.03],"volume_scatter_density":21.0,"volume_anisotropy":0.22,"specular":0.5,"subsurface":0.0,"micro_ripple_scale":0.0065,"micro_ripple_strength":0.075,"foam_strength":0.12}"#;
    let old: BeerLambertLiquidShader = serde_json::from_str(legacy).unwrap();
    assert_eq!(old.clear_fraction, 1.);
    assert_eq!(serde_json::to_string(&old).unwrap(), legacy);
    property(
        r#gen::tuple((f32_in(0.0..=1.), f32_in(-1.0..=1.), f32_in(0.0001..=1.))),
        |_, (fraction, g, scale)| {
            let mut shader = BeerLambertLiquidShader {
                clear_fraction: fraction,
                heterogeneity_strength: 1. - fraction,
                subsurface_scale_m: scale,
                subsurface_anisotropy: g,
                coat_ripple_strength: fraction,
                clear_ior: Some(1. + scale),
                ..old.clone()
            };
            prop_assert!(shader.validate().is_ok());
            let encoded = serde_json::to_vec(&shader).unwrap();
            let decoded: BeerLambertLiquidShader = serde_json::from_slice(&encoded).unwrap();
            prop_assert_eq!(&decoded, &shader);
            shader.clear_fraction = 1.01 + fraction;
            prop_assert!(shader.validate().is_err());
            shader.clear_fraction = fraction;
            shader.subsurface_radius[0] = f32::NAN;
            prop_assert!(shader.validate().is_err());
            shader.subsurface_radius[0] = 1.;
            shader.coat_ripple_scale = 0.;
            prop_assert!(shader.validate().is_err());
        },
    )
    .property_id("P-FLUID-GPU-17")
    .title("Legacy optical bytes and layered optics validation")
    .seed(0xBAF1_0008)
    .check();
}

// ---------------------------------------------------------------------------
// Adversarial expansion: BFLUID01 cache codec, Stefan cooling, porous wetting
// ---------------------------------------------------------------------------

fn track3_mesh(seed: u64, vertices: usize, offset: f32) -> FluidMesh {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next = || -> u64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut positions = Vec::with_capacity(vertices);
    let mut normals = Vec::with_capacity(vertices);
    let mut velocities = Vec::with_capacity(vertices);
    for _ in 0..vertices {
        let mut unit = || ((next() >> 40) as f32) / (1u64 << 24) as f32;
        positions.push([
            unit() * 4.0 - 2.0 + offset,
            unit() * 4.0 - 2.0,
            unit() * 4.0 - 2.0,
        ]);
        let normal = glam::Vec3::new(unit() * 2.0 - 1.0, unit() * 2.0 - 1.0, unit() * 2.0 - 1.0);
        normals.push(normal.try_normalize().unwrap_or(glam::Vec3::Z).to_array());
        velocities.push([unit() - 0.5, unit() - 0.5, unit() - 0.5]);
    }
    let mut indices = Vec::new();
    if vertices >= 3 {
        for vertex in 1..vertices - 1 {
            indices.extend_from_slice(&[0, vertex as u32, (vertex + 1) as u32]);
        }
    }
    FluidMesh {
        positions,
        normals,
        velocities,
        indices,
        active_cells: vertices as u32,
        vertex_overflow: vertices.is_multiple_of(3),
        triangle_overflow: vertices.is_multiple_of(5),
        extract_ms: 0.25 + f64::from(offset) * 0.5,
    }
}

fn assert_quantized_vectors(expected: &[[f32; 3]], actual: &[[f32; 3]], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label} length");
    if expected.is_empty() {
        return;
    }
    let mut low = [f32::INFINITY; 3];
    let mut high = [f32::NEG_INFINITY; 3];
    for value in expected {
        for axis in 0..3 {
            low[axis] = low[axis].min(value[axis]);
            high[axis] = high[axis].max(value[axis]);
        }
    }
    for (index, (want, got)) in expected.iter().zip(actual).enumerate() {
        for axis in 0..3 {
            assert!(got[axis].is_finite(), "{label}[{index}] non-finite");
            let tolerance = (high[axis] - low[axis]) / 65535.0 + 1.0e-6;
            assert!(
                (got[axis] - want[axis]).abs() <= tolerance,
                "{label}[{index}][{axis}] {} vs {} (tolerance {tolerance})",
                got[axis],
                want[axis]
            );
        }
    }
}

fn assert_bfluid_mesh_parity(expected: &FluidMesh, actual: &FluidMesh, label: &str) {
    assert_eq!(actual.indices, expected.indices, "{label} topology");
    assert_eq!(
        actual.active_cells, expected.active_cells,
        "{label} active cells"
    );
    assert_eq!(
        actual.vertex_overflow, expected.vertex_overflow,
        "{label} vertex flag"
    );
    assert_eq!(
        actual.triangle_overflow, expected.triangle_overflow,
        "{label} triangle flag"
    );
    assert_eq!(
        actual.extract_ms.to_bits(),
        expected.extract_ms.to_bits(),
        "{label} extract_ms"
    );
    assert_quantized_vectors(&expected.positions, &actual.positions, "position");
    assert_quantized_vectors(&expected.velocities, &actual.velocities, "velocity");
    assert_eq!(
        actual.normals.len(),
        expected.normals.len(),
        "normal length"
    );
    for (index, (want, got)) in expected.normals.iter().zip(&actual.normals).enumerate() {
        for axis in 0..3 {
            assert!(got[axis].is_finite(), "normal[{index}] non-finite");
            assert!(
                (got[axis] - want[axis]).abs() <= 2.0e-3,
                "normal[{index}][{axis}] {} vs {}",
                got[axis],
                want[axis]
            );
        }
        let length = (got[0] * got[0] + got[1] * got[1] + got[2] * got[2]).sqrt();
        assert!(
            (length - 1.0).abs() <= 2.0e-3,
            "normal[{index}] not unit length: {length}"
        );
    }
}

fn assert_bfluid_surface_parity(
    expected: &ba_ffi::test_hooks::BfluidSurface,
    actual: &ba_ffi::test_hooks::BfluidSurface,
) {
    assert_bfluid_mesh_parity(expected.liquid(), actual.liquid(), "liquid");
    match (expected.spray(), actual.spray()) {
        (Some(want), Some(got)) => assert_bfluid_mesh_parity(want, got, "spray"),
        (None, None) => {}
        (want, got) => panic!(
            "spray presence mismatch: expected {} got {}",
            want.is_some(),
            got.is_some()
        ),
    }
    match (expected.wetting(), actual.wetting()) {
        (Some((want_mesh, want_mask)), Some((got_mesh, got_mask))) => {
            assert_bfluid_mesh_parity(want_mesh, got_mesh, "wetting mesh");
            assert_eq!(got_mask.len(), want_mask.len(), "wet mask length");
            for (want, got) in want_mask.iter().zip(got_mask) {
                assert!(got.is_finite() && *got >= 0.0 && *got <= 1.0);
                assert!(
                    (got - want).abs() <= 1.0 / 65535.0 + 1.0e-6,
                    "wet mask {got} vs {want}"
                );
            }
        }
        (None, None) => {}
        (want, got) => panic!(
            "wetting presence mismatch: expected {} got {}",
            want.is_some(),
            got.is_some()
        ),
    }
}

#[tear_pbt::test]
fn p_fluid_bfluid01_multiframe_roundtrip_and_corruption() {
    use ba_ffi::sim_persist::BFLUID01_MAGIC;
    use ba_ffi::test_hooks::{
        BfluidSurface, decode_bfluid01, encode_bfluid01, read_bfluid_frame, write_bfluid_frame,
    };
    use std::fs;

    let cases = r#gen::tuple((
        r#gen::u32_range(2..=4),
        r#gen::u32_range(0..=1_000_000),
        r#gen::u32_range(0..=1_024),
    ));
    property(cases, |cx, (frame_count, seed, hash_seed)| {
        cx.collect(format!("frames={frame_count} seed={seed}"));
        let hash = *blake3::hash(&hash_seed.to_le_bytes()).as_bytes();
        let tmp = tempfile::tempdir().unwrap();
        let mut frames = Vec::new();
        for index in 0..frame_count {
            let frame = 1 + index * 2;
            let state = u64::from(seed)
                .wrapping_add(u64::from(index).wrapping_mul(0x9E37_79B9))
                .wrapping_add(u64::from(hash_seed) << 7);
            let vertices = match index % 4 {
                0 => 0,
                1 => 3 + (state % 5) as usize,
                2 => 9 + (state % 13) as usize,
                _ => 1 + (state % 2) as usize,
            };
            let mesh = track3_mesh(state, vertices, index as f32 * 0.4);
            let spray = ((state >> 7) & 1 == 1).then(|| {
                track3_mesh(
                    state ^ 0xA5,
                    4 + (state % 7) as usize,
                    -(index as f32) * 0.2,
                )
            });
            let wetting = ((state >> 9) & 1 == 1).then(|| {
                let count = vertices.max(3);
                let wet = track3_mesh(state ^ 0x5A, count, 0.15);
                let mask: Vec<f32> = (0..count)
                    .map(|i| (i as f32 + 0.25) / count as f32)
                    .collect();
                (wet, mask)
            });
            let surface = BfluidSurface::new(mesh, spray, wetting);
            let encoded = encode_bfluid01(frame, &surface).unwrap();
            prop_assert_eq!(&encoded[..8], &BFLUID01_MAGIC);
            prop_assert!(encoded.len() > 48);
            let decoded = decode_bfluid01(&encoded, frame).unwrap();
            assert_bfluid_surface_parity(&surface, &decoded);

            let disk_path = write_bfluid_frame(tmp.path(), hash, frame, &surface).unwrap();
            let loaded = read_bfluid_frame(tmp.path(), hash, frame)
                .unwrap()
                .expect("written BFLUID01 frame must be readable");
            assert_bfluid_surface_parity(&surface, &loaded);

            let original = fs::read(&disk_path).unwrap();
            let truncated = &original[..47.min(original.len())];
            fs::write(&disk_path, truncated).unwrap();
            prop_assert!(read_bfluid_frame(tmp.path(), hash, frame).is_err());
            let mut bad_magic = original.clone();
            bad_magic[0] ^= 0xFF;
            fs::write(&disk_path, &bad_magic).unwrap();
            prop_assert!(read_bfluid_frame(tmp.path(), hash, frame).is_err());
            fs::write(&disk_path, &original).unwrap();
            frames.push((frame, surface, encoded));
        }
        prop_assert!(
            read_bfluid_frame(tmp.path(), hash, 999_999)
                .unwrap()
                .is_none()
        );

        let (frame, _surface, encoded) = frames.last().unwrap();
        let frame = *frame;
        for cut in 0..48usize.min(encoded.len()) {
            prop_assert!(
                decode_bfluid01(&encoded[..cut], frame).is_err(),
                "truncated header {cut} accepted"
            );
        }
        for cut in [encoded.len() / 2, encoded.len() - 1, 48] {
            if cut >= 48 && cut < encoded.len() {
                prop_assert!(
                    decode_bfluid01(&encoded[..cut], frame).is_err(),
                    "truncated payload {cut} accepted"
                );
                let mut with_digest = encoded[..cut].to_vec();
                let digest = blake3::hash(&with_digest[48..]);
                with_digest[32..48].copy_from_slice(&digest.as_bytes()[..16]);
                prop_assert!(
                    decode_bfluid01(&with_digest, frame).is_err(),
                    "truncated payload with matching checksum accepted"
                );
            }
        }
        let mut bad_magic = encoded.clone();
        bad_magic[0] ^= 0xFF;
        prop_assert!(decode_bfluid01(&bad_magic, frame).is_err());
        let mut flipped_version = encoded.clone();
        let version = u32::from_le_bytes(flipped_version[8..12].try_into().unwrap());
        flipped_version[8..12].copy_from_slice(&(version ^ 0xFFFF).to_le_bytes());
        prop_assert!(decode_bfluid01(&flipped_version, frame).is_err());
        let mut wrong_frame = encoded.clone();
        wrong_frame[16..20].copy_from_slice(&(frame.wrapping_add(1)).to_le_bytes());
        prop_assert!(decode_bfluid01(&wrong_frame, frame).is_err());
        let mut bad_flags = encoded.clone();
        bad_flags[12..16].copy_from_slice(&0u32.to_le_bytes());
        prop_assert!(decode_bfluid01(&bad_flags, frame).is_err());
        if encoded.len() > 48 {
            let mut flipped_payload = encoded.clone();
            let last = flipped_payload.len() - 1;
            flipped_payload[last] ^= 0x01;
            prop_assert!(decode_bfluid01(&flipped_payload, frame).is_err());
            let flags = u32::from_le_bytes(encoded[12..16].try_into().unwrap());
            if flags & 2 != 0 {
                let mut corrupt_stream = encoded.clone();
                corrupt_stream[48] ^= 0xFF;
                let digest = blake3::hash(&corrupt_stream[48..]);
                corrupt_stream[32..48].copy_from_slice(&digest.as_bytes()[..16]);
                prop_assert!(
                    decode_bfluid01(&corrupt_stream, frame).is_err(),
                    "corrupt zstd payload with matching checksum accepted"
                );
            }
        }
    })
    .property_id("P-FLUID-GPU-18")
    .title("BFLUID01 multi-frame caches preserve topology and reject corruption")
    .seed(0xBAF1_0018)
    .runs(8)
    .check();
}

fn track3_plane_collider(id: &str, offset: f32) -> Collider {
    Collider {
        id: id.into(),
        shape: ColliderShape::Plane {
            normal: [0.0, 0.0, 1.0],
            offset,
        },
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

fn track3_live_mass(fluid: &FluidSession) -> (usize, f64) {
    let particles = fluid.read_particles().expect("read liquid particles");
    let mut count = 0usize;
    let mut mass = 0.0f64;
    for particle in &particles {
        if particle.c2_flags[3].to_bits() & 1 != 0 && particle.pos_mass[3] > 0.0 {
            count += 1;
            mass += f64::from(particle.pos_mass[3]);
        }
    }
    (count, mass)
}

fn track3_mean_liquid_temp_c(fluid: &FluidSession, source_c: f32) -> f32 {
    let particles = fluid.read_particles().expect("read liquid particles");
    let mut weighted = 0.0f64;
    let mut mass_sum = 0.0f64;
    for particle in &particles {
        if particle.c2_flags[3].to_bits() & 1 == 0 || particle.pos_mass[3] <= 0.0 {
            continue;
        }
        let flags = particle.c2_flags[3].to_bits();
        let q = (flags >> 23) & 0x1ff;
        let temperature = if q == 0 {
            source_c
        } else {
            -60.0 + ((q - 1) as f32 / 510.0) * 180.0
        };
        let mass = f64::from(particle.pos_mass[3]);
        weighted += mass * f64::from(temperature);
        mass_sum += mass;
    }
    if mass_sum > 1.0e-12 {
        (weighted / mass_sum) as f32
    } else {
        source_c
    }
}

fn track3_snow_ice_mass(snow: &ba_snow_gpu::SnowSession) -> f64 {
    snow.solver()
        .read_particles()
        .expect("read snow particles")
        .iter()
        .map(|particle| f64::from(snow.solver().particle_mass(particle)))
        .sum()
}

fn track3_snow_pad(
    ctx: std::sync::Arc<ba_fluid_gpu::gpu_context::GpuContext>,
) -> ba_snow_gpu::SnowSession {
    use ba_snow_gpu::{
        SnowCollider, SnowConfig, SnowMaterial, SnowSceneConfig, SnowSession, Volume, VolumeShape,
    };

    let floor = SnowCollider::new(
        "floor",
        ColliderShape::Plane {
            normal: [0.0, 0.0, 1.0],
            offset: 0.0,
        },
    )
    .grip(0.5, 40.0);
    let cfg = SnowSceneConfig {
        solver: SnowConfig {
            cell: 0.025,
            fps: 24.0,
            min: [-0.45, -0.45, -0.05],
            max: [0.45, 0.45, 0.55],
            materials: vec![SnowMaterial::packed()],
            colliders: vec![floor],
            ..SnowConfig::default()
        },
        volumes: vec![Volume {
            shape: VolumeShape::Box {
                min: [-0.32, -0.32, 0.0],
                max: [0.32, 0.32, 0.14],
            },
            velocity: [0.0; 3],
            material: 0,
            at_rest: true,
        }],
        ..SnowSceneConfig::default()
    };
    SnowSession::with_context(ctx, cfg).expect("snow session")
}

/// Stefan enthalpy phase change must melt with warm liquid, refreeze sub-zero liquid into
/// glaze without melting ice, conserve total water+ice+glaze mass and keep every porous
/// wetting quantity finite, non-negative and bounded.
#[test]
fn p_fluid_snow_stefan_latent_heat_and_porous_wetting_conservation() {
    use ba_snow_gpu::{CoupledStepper, SnowLiquidCoupling, derive_stain_color};

    if !gpu_available() {
        return;
    }
    let ctx = ba_fluid_gpu::gpu_context::GpuContext::acquire().expect("GPU required");

    struct Outcome {
        ice_start: f64,
        ice_end: f64,
        mass_start: f64,
        mass_end: f64,
        free_start: f64,
        free_end: f64,
        melted_kg: f64,
        pore_kg: f64,
        glaze_kg: f64,
        max_saturation: f32,
        max_glaze_frac: f32,
        temp_start: f32,
        temp_end: f32,
    }

    let run_case = |preset: LiquidPreset,
                    temp_c: f32,
                    snow_temp_c: f32,
                    end_frame: u32,
                    frames: u32|
     -> Outcome {
        let mut snow = track3_snow_pad(ctx.clone());
        let mut domain = valid_domain(36, SolverMode::Liquid);
        domain.domain_min = [-0.4, -0.4, 0.0];
        domain.domain_max = [0.4, 0.4, 0.55];
        domain.resolution = [36, 36, 26];
        domain.fps = 24.0;
        domain.liquid = LiquidConfig::from_preset(preset);
        domain.liquid.max_particles = domain.liquid.max_particles.max(200_000);

        let mut fluid = FluidSession::new();
        fluid.init_domain(domain).expect("init domain");
        fluid
            .add_obstacle(track3_plane_collider("floor", 0.0))
            .expect("floor");
        fluid
            .add_emitter(LiquidEmitter {
                id: "pour".into(),
                shape: LiquidEmitterShape::Jet {
                    origin: [0.0, 0.0, 0.24],
                    direction: [0.0, 0.0, -1.0],
                    radius: 0.055,
                },
                initial_velocity: [0.0, 0.0, -1.8],
                continuous: true,
                particles_per_cell: 8,
                start_frame: 0,
                end_frame: Some(end_frame),
                jitter: 0.5,
                enabled: true,
                keyframes: Vec::new(),
                phase: None,
            })
            .expect("emitter");

        let coupling = SnowLiquidCoupling {
            liquid_temp_c: temp_c,
            snow_temp_c,
            melt_rate: 1.0,
            thermal_conductance: 1.0,
            momentum_transfer: 0.35,
            stain_color: derive_stain_color(preset, None),
            ..SnowLiquidCoupling::default()
        };

        let ice_initial = track3_snow_ice_mass(&snow);
        let baseline_call = usize::try_from(end_frame).unwrap() + 2;
        let mut temp_start = temp_c;
        let mut baseline = None;
        for call in 1..=usize::try_from(frames).unwrap() {
            CoupledStepper::step_frame(&mut fluid, &mut snow, &coupling).expect("coupled step");
            if call == 1 {
                temp_start = track3_mean_liquid_temp_c(&fluid, temp_c);
            }
            if call == baseline_call {
                let (_live, free) = track3_live_mass(&fluid);
                let stats = snow.solver().read_coupling_stats().expect("stats baseline");
                let ice = track3_snow_ice_mass(&snow);
                let total = ice + free + stats.pore_liquid_mass_kg + stats.glaze_mass_kg;
                baseline = Some((free, total));
            }
        }

        let (free_start, mass_start) =
            baseline.expect("frame count must exceed the emitter window");
        let (_live_end, free_end) = track3_live_mass(&fluid);
        let stats_end = snow.solver().read_coupling_stats().expect("stats end");
        let ice_end = track3_snow_ice_mass(&snow);
        let mass_end = ice_end + free_end + stats_end.pore_liquid_mass_kg + stats_end.glaze_mass_kg;
        let temp_end = track3_mean_liquid_temp_c(&fluid, temp_c);
        Outcome {
            ice_start: ice_initial,
            ice_end,
            mass_start,
            mass_end,
            free_start,
            free_end,
            melted_kg: (ice_initial - ice_end).max(0.0),
            pore_kg: stats_end.pore_liquid_mass_kg,
            glaze_kg: stats_end.glaze_mass_kg,
            max_saturation: stats_end.max_saturation,
            max_glaze_frac: stats_end.max_glaze_frac,
            temp_start,
            temp_end,
        }
    };

    let warm = run_case(LiquidPreset::ArterialBlood, 37.0, -4.0, 14, 18);
    let freeze = run_case(LiquidPreset::Water, -2.0, -6.0, 8, 18);

    for (label, outcome) in [("warm", &warm), ("freeze", &freeze)] {
        for (name, value) in [
            ("ice_start", outcome.ice_start),
            ("ice_end", outcome.ice_end),
            ("mass_start", outcome.mass_start),
            ("mass_end", outcome.mass_end),
            ("free_start", outcome.free_start),
            ("free_end", outcome.free_end),
            ("melted", outcome.melted_kg),
            ("pore", outcome.pore_kg),
            ("glaze", outcome.glaze_kg),
        ] {
            assert!(
                value.is_finite() && value >= 0.0,
                "{label} {name} is invalid: {value}"
            );
        }
        assert!(
            outcome.max_saturation.is_finite()
                && (0.0..=1.0 + 1.0e-4).contains(&outcome.max_saturation),
            "{label} saturation {} out of bounds",
            outcome.max_saturation
        );
        assert!(
            outcome.max_glaze_frac.is_finite()
                && (0.0..=1.0 + 1.0e-3).contains(&outcome.max_glaze_frac),
            "{label} glaze fraction {} out of bounds",
            outcome.max_glaze_frac
        );
        assert!(
            outcome.temp_start.is_finite()
                && outcome.temp_end.is_finite()
                && (-60.0..=120.0).contains(&outcome.temp_start)
                && (-60.0..=120.0).contains(&outcome.temp_end),
            "{label} particle temperatures {} -> {} out of range",
            outcome.temp_start,
            outcome.temp_end
        );
        let drift =
            ((outcome.mass_end - outcome.mass_start) / outcome.mass_start.max(1.0e-12)).abs();
        assert!(
            drift < 0.01,
            "{label} total water+ice+glaze mass drifted {:.3}% ({} -> {})",
            drift * 100.0,
            outcome.mass_start,
            outcome.mass_end
        );
        assert!(
            outcome.free_end <= outcome.free_start * 1.01 + 1.0e-4,
            "{label} free liquid grew after emission stopped: {} -> {}",
            outcome.free_start,
            outcome.free_end
        );
        assert!(
            outcome.pore_kg + outcome.glaze_kg <= outcome.mass_start * 1.01 + 1.0e-6,
            "{label} absorbed mass {} exceeds available mass {}",
            outcome.pore_kg + outcome.glaze_kg,
            outcome.mass_start
        );
    }

    assert!(
        warm.temp_end < warm.temp_start,
        "warm liquid must lose sensible heat toward the freezing point: {} -> {}",
        warm.temp_start,
        warm.temp_end
    );
    assert!(
        freeze.temp_end <= 0.5 && freeze.temp_end >= freeze.temp_start - 0.5,
        "sub-zero liquid must approach the 0 C phase threshold, not overshoot it: {} -> {}",
        freeze.temp_start,
        freeze.temp_end
    );
    assert!(
        warm.melted_kg > 0.01 && warm.pore_kg > 0.01 && warm.max_saturation > 0.15,
        "37 C blood must infiltrate and melt snow: melted={} pore={} max_Sw={}",
        warm.melted_kg,
        warm.pore_kg,
        warm.max_saturation
    );
    assert!(
        freeze.glaze_kg > 0.005 && freeze.max_glaze_frac > 0.005,
        "-2 C water on cold snow must refreeze into glaze: glaze={} phi={}",
        freeze.glaze_kg,
        freeze.max_glaze_frac
    );
    assert!(
        freeze.melted_kg < 0.001,
        "-2 C water must not melt snow: melted={}",
        freeze.melted_kg
    );
    assert!(
        warm.melted_kg > freeze.melted_kg * 2.0 + 0.005,
        "warm liquid must melt more latent ice than sub-zero liquid: warm={} freeze={}",
        warm.melted_kg,
        freeze.melted_kg
    );
}

/// Stefan-Boltzmann radiative cooling must monotonically lower hot gas temperature toward
/// the ambient floor without ever crossing it, and removing the radiative term must slow it.
#[test]
fn p_fluid_gas_stefan_radiative_cooling_monotonic_toward_ambient() {
    use ba_fluid_gpu::config::{GasConfig, GasPreset};
    use ba_fluid_gpu::emitter::{GasEmitter, GasEmitterShape};

    if !gpu_available() {
        return;
    }
    let ambient = 300.0f32;

    let run = |radiative: f32| -> Vec<f32> {
        let mut domain = valid_domain(16, SolverMode::Gas);
        domain.resolution = [16; 3];
        domain.domain_min = [-0.5; 3];
        domain.domain_max = [0.5; 3];
        domain.fps = 24.0;
        domain.gas = GasConfig {
            temp_cooling: 0.0,
            radiative_cooling: radiative,
            density_dissipation: 0.0,
            fuel_dissipation: 0.0,
            flame_dissipation: 0.0,
            velocity_damping: 0.0,
            buoyancy_alpha: 0.0,
            buoyancy_beta: 0.0,
            vorticity: 0.0,
            burn_rate: 0.0,
            heat_release_k: 0.0,
            pressure_iters: 8,
            ..GasConfig::from_preset(GasPreset::Fire)
        };
        domain.gas.ambient_temp_k = ambient;
        domain.gas.ignition_temp_k = 5000.0;
        domain.validate().expect("gas domain validate");

        let mut session = FluidSession::new();
        session.init_domain(domain).expect("init gas domain");
        session
            .add_gas_emitter(GasEmitter {
                id: "hot_puff".into(),
                shape: GasEmitterShape::Sphere {
                    center: [0.0, 0.0, 0.0],
                    radius: 0.15,
                },
                density: 1.0,
                temperature_k: 4000.0,
                fuel: 0.0,
                speed: 0.0,
                emission_rate: 2.0,
                start_frame: 0,
                end_frame: Some(0),
                enabled: true,
            })
            .expect("emitter");

        let mut readings = Vec::new();
        for frame in 0..12 {
            let telemetry = session.step_frame().expect("gas step");
            let gas = telemetry.gas.expect("gas telemetry");
            assert!(
                gas.max_temp_k.is_finite() && gas.max_temp_k >= ambient - 1.0e-3,
                "frame {frame}: max temperature {} crossed ambient {ambient}",
                gas.max_temp_k
            );
            readings.push(gas.max_temp_k);
            if frame < 11 {
                continue;
            }
            let volume = session.extract_gas_frame(1.0e-4).expect("extract gas");
            assert!(
                volume.max_temp_k.is_finite() && volume.max_temp_k >= ambient - 1.0e-3,
                "volume max temperature {} invalid",
                volume.max_temp_k
            );
            assert!(volume.total_density.is_finite() && volume.total_density >= 0.0);
            let mut saw_hot = false;
            for brick in &volume.active_bricks {
                for value in brick.temperature.iter() {
                    assert!(
                        value.is_finite() && *value >= ambient - 1.0e-3 && *value <= 8000.0,
                        "voxel temperature {value} out of physical bounds"
                    );
                    saw_hot |= *value > ambient + 100.0;
                }
                for value in brick.density.iter().chain(&brick.flame) {
                    assert!(value.is_finite() && *value >= 0.0);
                }
                for velocity in &brick.velocity {
                    assert!(velocity.iter().all(|lane| lane.is_finite()));
                }
            }
            assert!(saw_hot, "final gas volume lost its hot core");
        }
        readings
    };

    let radiated = run(1.0);
    let control = run(0.0);
    assert!(
        radiated[0] > ambient + 500.0,
        "hot emitter did not inject a hot gas puff: {}",
        radiated[0]
    );
    for pair in radiated.windows(2) {
        assert!(
            pair[1] <= pair[0] + 1.0e-3,
            "Stefan-Boltzmann cooling was not monotonic: {} -> {}",
            pair[0],
            pair[1]
        );
    }
    let radiated_end = *radiated.last().unwrap();
    let control_end = *control.last().unwrap();
    assert!(
        radiated_end < radiated[0] - 1.0,
        "radiative term did not cool the gas core: {} -> {radiated_end}",
        radiated[0]
    );
    assert!(
        control_end <= control[0] + 1.0e-3,
        "zero-cooling control gained heat: {} -> {control_end}",
        control[0]
    );
    assert!(
        radiated_end < control_end - 5.0,
        "Stefan-Boltzmann term must cool faster than the zero-radiation control: {radiated_end} vs {control_end}"
    );
}

/// Porous thin-film absorption must remove liquid monotonically without creating mass:
/// remaining volume stays finite, non-negative and bounded by the seeded volume, while
/// the zero-absorption control conserves it.
#[test]
fn p_fluid_thin_film_porous_absorption_conserves_mass() {
    use ba_fluid_gpu::gpu_context::GpuContext;
    use ba_fluid_gpu::thin_film::{ThinFilmConfig, ThinFilmSolver};

    if !gpu_available() {
        return;
    }
    let ctx = GpuContext::acquire().expect("GPU required");
    let seed_volume = 1.0e-5f32;
    let config = |absorption_rate: f32| ThinFilmConfig {
        capillary: None,
        resolution: [24, 24],
        origin: [0.0; 3],
        tangent_u: [1.0, 0.0, 0.0],
        tangent_v: [0.0, 0.0, 1.0],
        width_m: 0.24,
        height_m: 0.24,
        density: 1000.0,
        viscosity: 0.001,
        surface_tension: 0.072,
        slip_length: 0.0,
        contact_angle_deg: 45.0,
        hysteresis_pa: 0.0,
        yield_stress: 0.0,
        heterogeneity: 0.0,
        gravity: [0.0, 0.0, -9.81],
        absorption_rate,
        capture_band_m: 0.01,
        open_bottom: false,
        substeps_per_frame: 4,
    };

    let run = |rate: f32| -> Vec<f64> {
        let mut film = ThinFilmSolver::new(ctx.clone(), config(rate)).expect("thin film");
        film.deposit_splat(0.12, 0.16, 0.04, seed_volume)
            .expect("deposit");
        let mut volumes = Vec::new();
        for _ in 0..16 {
            let stats = film.step_frame(1.0 / 24.0, None).expect("thin film step");
            assert!(
                stats.total_volume_m3.is_finite()
                    && stats.total_volume_m3 >= 0.0
                    && stats.total_volume_m3 <= f64::from(seed_volume) * 1.01 + 1.0e-12,
                "film volume {} escaped [0, {seed_volume}]",
                stats.total_volume_m3
            );
            assert!(stats.max_thickness_m.is_finite() && stats.max_thickness_m >= 0.0);
            assert!(stats.wetted_area_m2.is_finite() && stats.wetted_area_m2 >= 0.0);
            assert!(stats.step_ms.is_finite());
            volumes.push(stats.total_volume_m3);
        }
        let state = film.read_state().expect("read state");
        for cell in state {
            assert!(
                cell.iter().all(|value| value.is_finite()),
                "non-finite thin-film cell {cell:?}"
            );
            assert!(cell[0] >= 0.0, "negative film thickness {}", cell[0]);
            assert!(
                (0.0..=1.0 + 1.0e-5).contains(&cell[3]),
                "wetness {} out of bounds",
                cell[3]
            );
        }
        volumes
    };

    let control = run(0.0);
    let control_end = *control.last().unwrap();
    let control_drift = ((control_end - f64::from(seed_volume)) / f64::from(seed_volume)).abs();
    assert!(
        control_drift < 0.005,
        "zero-absorption film leaked {:.3}% of its mass",
        control_drift * 100.0
    );

    let absorbed = run(8.0);
    for pair in absorbed.windows(2) {
        assert!(
            pair[1] <= pair[0] + 1.0e-12,
            "porous absorption created liquid: {} -> {}",
            pair[0],
            pair[1]
        );
    }
    let absorbed_end = *absorbed.last().unwrap();
    let absorbed_mass = f64::from(seed_volume) - absorbed_end;
    assert!(
        absorbed_end < f64::from(seed_volume) * 0.5,
        "porous absorption barely removed liquid: {absorbed_end} of {seed_volume}"
    );
    assert!(
        absorbed_mass.is_finite()
            && absorbed_mass > 0.0
            && absorbed_mass <= f64::from(seed_volume) * 1.01 + 1.0e-12,
        "absorbed mass {absorbed_mass} out of bounds for seed {seed_volume}"
    );
    assert!(
        absorbed_end + absorbed_mass <= f64::from(seed_volume) * 1.01 + 1.0e-12,
        "remaining + absorbed mass exceeded the seeded mass"
    );
}
