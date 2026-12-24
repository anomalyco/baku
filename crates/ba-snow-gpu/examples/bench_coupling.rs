//! Benchmarks uncoupled snow, uncoupled liquid, and two-way GPU coupled
//! snow + liquid per-frame GPU wall time on the active GPU.
use std::sync::Arc;
use std::time::Instant;

use ba_fluid_gpu::{
    DomainConfig, LiquidConfig, LiquidPreset,
    collider::{Collider, ColliderShape},
    emitter::{LiquidEmitter, LiquidEmitterShape},
    gpu_context::GpuContext,
    session::FluidSession,
};
use ba_snow_gpu::{
    CoupledStepper, SnowCollider, SnowConfig, SnowLiquidCoupling, SnowMaterial, SnowSceneConfig,
    SnowSession, Volume, VolumeShape, derive_stain_color,
};

fn build_pair(ctx: Arc<GpuContext>) -> (FluidSession, SnowSession) {
    let snow_cfg = SnowSceneConfig {
        solver: SnowConfig {
            cell: 0.02,
            fps: 24.0,
            min: [-0.6, -0.6, -0.05],
            max: [0.6, 0.6, 0.8],
            materials: vec![SnowMaterial::packed()],
            colliders: vec![
                SnowCollider::new(
                    "floor",
                    ColliderShape::Plane {
                        normal: [0.0, 0.0, 1.0],
                        offset: 0.0,
                    },
                )
                .grip(0.5, 40.0),
            ],
            ..SnowConfig::default()
        },
        volumes: vec![Volume {
            shape: VolumeShape::Box {
                min: [-0.45, -0.45, 0.0],
                max: [0.45, 0.45, 0.16],
            },
            velocity: [0.0; 3],
            material: 0,
            at_rest: true,
        }],
        ..SnowSceneConfig::default()
    };
    let snow = SnowSession::with_context(ctx, snow_cfg).expect("snow session");

    let domain = DomainConfig {
        domain_min: [-0.5, -0.5, 0.0],
        domain_max: [0.5, 0.5, 0.75],
        resolution: [64, 64, 48],
        fps: 24.0,
        liquid: LiquidConfig::from_preset(LiquidPreset::ArterialBlood),
        ..DomainConfig::default()
    };
    let mut fluid = FluidSession::new();
    fluid.init_domain(domain).expect("init domain");
    fluid
        .add_obstacle(Collider {
            id: "floor".into(),
            shape: ColliderShape::Plane {
                normal: [0.0, 0.0, 1.0],
                offset: 0.0,
            },
            linear_velocity: [0.0; 3],
            angular_velocity: [0.0; 3],
            keyframes: Vec::new(),
            pivot: None,
            sticky: false,
            friction_override: None,
            adhesion_override: None,
            enabled: true,
        })
        .expect("floor");
    fluid
        .add_emitter(LiquidEmitter {
            id: "blood_jet".into(),
            shape: LiquidEmitterShape::Jet {
                origin: [0.0, 0.0, 0.40],
                direction: [0.0, 0.0, -1.0],
                radius: 0.055,
            },
            initial_velocity: [0.0, 0.0, -5.5],
            continuous: true,
            particles_per_cell: 8,
            start_frame: 0,
            end_frame: Some(16),
            jitter: 0.5,
            enabled: true,
            keyframes: Vec::new(),
            phase: None,
        })
        .expect("emitter");
    (fluid, snow)
}

fn main() {
    let ctx = GpuContext::acquire().expect("gpu");
    println!("GPU: {} ({})", ctx.summary.name, ctx.summary.backend);
    let frames = 16usize;

    // 1. Uncoupled snow-only (zero coupling state)
    let (_, mut snow_only) = build_pair(Arc::clone(&ctx));
    let _ = snow_only.step().expect("warmup");
    let t0 = Instant::now();
    for _ in 0..frames {
        snow_only.step().expect("snow step");
    }
    let snow_only_ms = t0.elapsed().as_secs_f64() * 1000.0 / frames as f64;
    let snow_only_particles = snow_only.solver().stats().particles;

    // 2. Uncoupled liquid-only (zero dynamic solid state)
    let (mut liq_only, _) = build_pair(Arc::clone(&ctx));
    let _ = liq_only.step_frame().expect("warmup");
    let t1 = Instant::now();
    for _ in 0..frames {
        liq_only.step_frame().expect("liquid step");
    }
    let liq_only_ms = t1.elapsed().as_secs_f64() * 1000.0 / frames as f64;
    let liq_only_particles = liq_only
        .last_telemetry()
        .and_then(|t| t.liquid.as_ref())
        .map_or(0, |l| l.particle_count);

    // 3. Coupled snow + liquid (two-way GPU)
    let (mut liq_c, mut snow_c) = build_pair(Arc::clone(&ctx));
    let coupling = SnowLiquidCoupling {
        stain_color: derive_stain_color(LiquidPreset::ArterialBlood, None),
        ..SnowLiquidCoupling::default()
    };
    let _ = CoupledStepper::step_frame(&mut liq_c, &mut snow_c, &coupling).expect("warmup");
    let t2 = Instant::now();
    for _ in 0..frames {
        CoupledStepper::step_frame(&mut liq_c, &mut snow_c, &coupling).expect("coupled step");
    }
    let coupled_ms = t2.elapsed().as_secs_f64() * 1000.0 / frames as f64;
    let uncoupled_sum_ms = snow_only_ms + liq_only_ms;
    let overhead_ms = coupled_ms - uncoupled_sum_ms;
    let active_snow = snow_c.solver().stats().active;

    println!("Snow-only ({snow_only_particles} pts):        {snow_only_ms:6.2} ms/frame");
    println!("Liquid-only ({liq_only_particles} pts, 64x64x48): {liq_only_ms:6.2} ms/frame");
    println!("Uncoupled sum:                   {uncoupled_sum_ms:6.2} ms/frame");
    println!("Coupled two-way ({active_snow} active snow): {coupled_ms:6.2} ms/frame");
    println!("Coupling overhead:               {overhead_ms:+6.2} ms/frame");
}