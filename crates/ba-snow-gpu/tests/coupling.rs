use std::sync::Arc;

use ba_fluid_gpu::{
    DomainConfig, LiquidConfig, LiquidPreset,
    collider::{Collider, ColliderShape},
    emitter::{LiquidEmitter, LiquidEmitterShape},
    gpu_context::GpuContext,
    session::FluidSession,
};
use ba_snow_gpu::{
    CoupledStepper, SnowCollider, SnowConfig, SnowLiquidCoupling, SnowMaterial, SnowSceneConfig,
    SnowSession, Volume, VolumeShape, cache, derive_stain_color, overlap_bounds,
};

fn blood_domain(min: [f32; 3], max: [f32; 3], res: [u32; 3]) -> DomainConfig {
    DomainConfig {
        domain_min: min,
        domain_max: max,
        resolution: res,
        fps: 24.0,
        liquid: LiquidConfig::from_preset(LiquidPreset::ArterialBlood),
        ..DomainConfig::default()
    }
}

fn make_emitter(
    id: &str,
    shape: LiquidEmitterShape,
    vel: [f32; 3],
    continuous: bool,
    start_frame: u32,
    end_frame: Option<u32>,
) -> LiquidEmitter {
    LiquidEmitter {
        id: id.into(),
        shape,
        initial_velocity: vel,
        continuous,
        particles_per_cell: 8,
        start_frame,
        end_frame,
        jitter: 0.5,
        enabled: true,
        keyframes: Vec::new(),
        phase: None,
    }
}

fn plane_collider(id: &str, offset: f32) -> Collider {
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

fn make_snow_pad(
    ctx: Arc<GpuContext>,
    min: [f32; 3],
    max: [f32; 3],
    pad_min: [f32; 3],
    pad_max: [f32; 3],
    floor_z: Option<f32>,
) -> SnowSession {
    let mut colliders = Vec::new();
    if let Some(z) = floor_z {
        colliders.push(
            SnowCollider::new(
                "floor",
                ColliderShape::Plane {
                    normal: [0.0, 0.0, 1.0],
                    offset: z,
                },
            )
            .grip(0.5, 40.0),
        );
    }
    let cfg = SnowSceneConfig {
        solver: SnowConfig {
            cell: 0.025,
            fps: 24.0,
            min,
            max,
            materials: vec![SnowMaterial::packed()],
            colliders,
            ..SnowConfig::default()
        },
        volumes: vec![Volume {
            shape: VolumeShape::Box {
                min: pad_min,
                max: pad_max,
            },
            velocity: [0.0; 3],
            material: 0,
            at_rest: true,
        }],
        ..SnowSceneConfig::default()
    };
    SnowSession::with_context(ctx, cfg).expect("snow session")
}

#[test]
fn uncoupled_scenes_allocate_zero_coupling_state() {
    let ctx = GpuContext::acquire().expect("gpu");
    let mut snow = make_snow_pad(
        Arc::clone(&ctx),
        [-0.4, -0.4, -0.05],
        [0.4, 0.4, 0.5],
        [-0.25, -0.25, 0.0],
        [0.25, 0.25, 0.12],
        Some(0.0),
    );
    assert!(!snow.solver().is_coupled());
    snow.step().expect("snow step");
    assert!(!snow.solver().is_coupled());
    let frame = snow.frame().expect("snow frame");
    assert!(
        frame.mesh.stain.is_empty(),
        "uncoupled snow must emit zero stain"
    );

    let domain = blood_domain([-0.4, -0.4, 0.0], [0.4, 0.4, 0.6], [32, 32, 24]);
    let mut fluid = FluidSession::new();
    fluid.init_domain(domain).expect("init domain");
    fluid
        .add_emitter(make_emitter(
            "drop",
            LiquidEmitterShape::Sphere {
                center: [0.0, 0.0, 0.35],
                radius: 0.06,
            },
            [0.0; 3],
            false,
            0,
            Some(0),
        ))
        .expect("emitter");
    fluid.step_frame().expect("fluid step");
    assert!(!fluid.liquid_solver().expect("liq").has_dynamic_solid());

    // Disabling coupling explicitly must keep both solvers uncoupled.
    let disabled = SnowLiquidCoupling::disabled();
    assert!(!CoupledStepper::prepare(&mut fluid, &mut snow, &disabled).expect("prepare"));
    assert!(!snow.solver().is_coupled());
    assert!(!fluid.liquid_solver().expect("liq").has_dynamic_solid());
}

#[test]
fn liquid_jet_wakes_carves_wets_and_stains_sleeping_snow() {
    let ctx = GpuContext::acquire().expect("gpu");
    let mut snow = make_snow_pad(
        Arc::clone(&ctx),
        [-0.45, -0.45, -0.05],
        [0.45, 0.45, 0.65],
        [-0.32, -0.32, 0.0],
        [0.32, 0.32, 0.16],
        Some(0.0),
    );

    let domain = blood_domain([-0.4, -0.4, 0.0], [0.4, 0.4, 0.6], [40, 40, 32]);
    let mut fluid = FluidSession::new();
    fluid.init_domain(domain).expect("init domain");
    fluid
        .add_obstacle(plane_collider("floor", 0.0))
        .expect("floor");
    fluid
        .add_emitter(make_emitter(
            "blood_jet",
            LiquidEmitterShape::Jet {
                origin: [0.0, 0.0, 0.36],
                direction: [0.0, 0.0, -1.0],
                radius: 0.05,
            },
            [0.0, 0.0, -5.5],
            true,
            0,
            Some(8),
        ))
        .expect("jet");

    let stain_rgb = derive_stain_color(LiquidPreset::ArterialBlood, None);
    let coupling = SnowLiquidCoupling {
        stain_color: stain_rgb,
        ..SnowLiquidCoupling::default()
    };

    // Baseline snow before stepping.
    let before = snow.solver().read_particles().expect("before particles");
    let top_before = before
        .iter()
        .filter(|p| p.position[0].hypot(p.position[1]) < 0.06)
        .map(|p| p.position[2])
        .fold(0.0f32, f32::max);
    let count_center_before = before
        .iter()
        .filter(|p| p.position[0].hypot(p.position[1]) < 0.07 && p.position[2] > 0.08)
        .count();

    let mut ever_woke = false;
    for _ in 0..8 {
        let stats = CoupledStepper::step_frame(&mut fluid, &mut snow, &coupling).expect("coupled");
        if stats.active > 0 {
            ever_woke = true;
        }
    }
    assert!(ever_woke, "blood jet must wake sleeping snow blocks");

    let after = snow.solver().read_particles().expect("after particles");
    let count_center_after = after
        .iter()
        .filter(|p| p.position[0].hypot(p.position[1]) < 0.07 && p.position[2] > 0.08)
        .count();
    let max_center_after = after
        .iter()
        .filter(|p| p.position[0].hypot(p.position[1]) < 0.05)
        .map(|p| p.position[2])
        .fold(0.0f32, f32::max);
    let displaced_fraction =
        1.0 - (count_center_after as f32 / count_center_before.max(1) as f32);
    let crater_depth = (top_before - max_center_after).max(0.0);
    println!(
        "crater proof: top_before={top_before:.4} max_center_after={max_center_after:.4} depth={crater_depth:.4}m center_count {count_center_before}->{count_center_after} (displaced {:.1}%)",
        displaced_fraction * 100.0
    );
    assert!(
        displaced_fraction > 0.15 || crater_depth > 0.015,
        "blood jet must carve a measurable crater into snow (depth={crater_depth:.4}, displaced={displaced_fraction:.3})"
    );

    // Verify wetness increase & crimson stain on particles + meshed vertices.
    let wet_stain = snow.solver().read_wet_stain().expect("wet stain");
    let max_wet = wet_stain.iter().map(|v| v[0]).fold(0.0f32, f32::max);
    let max_stain = wet_stain.iter().map(|v| v[1]).fold(0.0f32, f32::max);
    let stained_particles = wet_stain.iter().filter(|v| v[1] > 0.25).count();
    println!(
        "wet/stain proof: max_wet={max_wet:.3} max_stain={max_stain:.3} stained_particles={stained_particles}"
    );
    assert!(
        max_wet > 0.35,
        "snow wetness must rise under blood jet (got {max_wet})"
    );
    assert!(
        max_stain > 0.35,
        "snow stain must be deposited (got {max_stain})"
    );
    assert!(stained_particles > 10, "multiple snow particles must be stained");

    let frame = snow.frame().expect("coupled snow mesh");
    assert_eq!(frame.mesh.stain.len(), frame.mesh.positions.len());
    let mut stained_verts = 0usize;
    let mut clean_verts = 0usize;
    let mut max_red_ratio = 0.0f32;
    for (pos, st) in frame.mesh.positions.iter().zip(&frame.mesh.stain) {
        if st[3] > 0.25 {
            stained_verts += 1;
            max_red_ratio = max_red_ratio.max(st[0] / st[1].max(0.01));
        }
        if pos[0].hypot(pos[1]) > 0.26 && st[3] < 0.02 {
            clean_verts += 1;
        }
    }
    println!(
        "mesh stain proof: verts={} stained_verts={stained_verts} clean_outer_verts={clean_verts} max_red_ratio={max_red_ratio:.2}",
        frame.mesh.positions.len()
    );
    assert!(stained_verts > 20, "meshed snow must carry stained vertices");
    assert!(clean_verts > 20, "untouched outer snow must remain clean white");
    assert!(
        max_red_ratio > 3.0,
        "arterial blood stain must be strongly crimson (R >> G)"
    );

    // Verify .bsnow cache roundtrip preserves stain losslessly.
    let encoded = cache::encode(&frame).expect("encode bsnow with stain");
    let decoded = cache::decode(&encoded).expect("decode bsnow with stain");
    assert_eq!(decoded.mesh.stain.len(), frame.mesh.stain.len());
    let max_err = frame
        .mesh
        .stain
        .iter()
        .zip(&decoded.mesh.stain)
        .flat_map(|(a, b)| (0..4).map(move |c| (a[c] - b[c]).abs()))
        .fold(0.0f32, f32::max);
    assert!(
        max_err < 0.01,
        "bsnow stain roundtrip error too high: {max_err}"
    );
}

#[test]
fn snow_barrier_deflects_and_supports_falling_liquid() {
    let ctx = GpuContext::acquire().expect("gpu");

    // Drop a ball of blood from z=0.42 in a domain with floor at z=0.0.
    // In the coupled case, a thick snow platform sits at z=0.14..0.28 (with NO
    // rigid floor collider at z=0.28 in the liquid solver!).
    let run_drop = |with_snow: bool| -> f32 {
        let domain = blood_domain([-0.4, -0.4, 0.0], [0.4, 0.4, 0.65], [36, 36, 30]);
        let mut fluid = FluidSession::new();
        fluid.init_domain(domain).expect("init domain");
        fluid
            .add_emitter(make_emitter(
                "ball",
                LiquidEmitterShape::Sphere {
                    center: [0.0, 0.0, 0.42],
                    radius: 0.07,
                },
                [0.0; 3],
                false,
                0,
                Some(0),
            ))
            .expect("emitter");

        if with_snow {
            let mut snow = make_snow_pad(
                Arc::clone(&ctx),
                [-0.45, -0.45, 0.05],
                [0.45, 0.45, 0.65],
                [-0.32, -0.32, 0.14],
                [0.32, 0.32, 0.28],
                Some(0.14),
            );
            let coupling = SnowLiquidCoupling {
                momentum_transfer: 0.25,
                melt_rate: 0.0,
                ..SnowLiquidCoupling::default()
            };
            for _ in 0..8 {
                CoupledStepper::step_frame(&mut fluid, &mut snow, &coupling).expect("coupled");
            }
        } else {
            for _ in 0..8 {
                fluid.step_frame().expect("uncoupled fluid");
            }
        }
        let pts = fluid.read_particles().expect("read liquid particles");
        assert!(!pts.is_empty(), "liquid must have particles");
        pts.iter().map(|p| p.pos_mass[2]).sum::<f32>() / pts.len() as f32
    };

    let mean_z_free = run_drop(false);
    let mean_z_snow = run_drop(true);
    println!(
        "barrier proof: free_fall_mean_z={mean_z_free:.4}m vs snow_supported_mean_z={mean_z_snow:.4}m (delta=+{:.4}m)",
        mean_z_snow - mean_z_free
    );
    assert!(
        mean_z_snow > mean_z_free + 0.10,
        "snow barrier must support & deflect liquid above the snowpack (free={mean_z_free:.4}, snow={mean_z_snow:.4})"
    );
}

#[test]
fn overlap_bounds_detects_intersection_cleanly() {
    assert!(overlap_bounds([0.0; 3], [1.0; 3], [2.0; 3], [3.0; 3]).is_none());
    let ov = overlap_bounds(
        [-1.0, -1.0, 0.0],
        [1.0, 1.0, 1.0],
        [0.0, 0.0, 0.5],
        [2.0, 2.0, 2.0],
    )
    .expect("overlaps");
    assert_eq!(ov, ([0.0, 0.0, 0.5], [1.0, 1.0, 1.0]));
}

#[test]
fn warm_37c_blood_melts_deeper_cavity_and_more_ice_mass_than_cold_0_5c_control() {
    let ctx = GpuContext::acquire().expect("gpu");

    // Gentle low-speed pour so impact momentum alone does NOT blast a deep crater;
    // thermal phase-change melting (37 C vs 0.5 C) must drive the cavity & mass loss!
    let run_thermal = |temp_c: f32| -> (usize, usize, f32, f32, usize) {
        let mut snow = make_snow_pad(
            Arc::clone(&ctx),
            [-0.45, -0.45, -0.05],
            [0.45, 0.45, 0.55],
            [-0.32, -0.32, 0.0],
            [0.32, 0.32, 0.14],
            Some(0.0),
        );
        let initial_pts = snow.solver().read_particles().expect("init").len();
        let initial_mass: f32 = snow
            .solver()
            .read_particles()
            .expect("init")
            .iter()
            .map(|p| snow.solver().particle_mass(p))
            .sum();

        let domain = blood_domain([-0.4, -0.4, 0.0], [0.4, 0.4, 0.55], [36, 36, 26]);
        let mut fluid = FluidSession::new();
        fluid.init_domain(domain).expect("init domain");
        fluid
            .add_obstacle(plane_collider("floor", 0.0))
            .expect("floor");
        fluid
            .add_emitter(make_emitter(
                "pour",
                LiquidEmitterShape::Jet {
                    origin: [0.0, 0.0, 0.24],
                    direction: [0.0, 0.0, -1.0],
                    radius: 0.055,
                },
                [0.0, 0.0, -1.8],
                true,
                0,
                Some(14),
            ))
            .expect("emitter");

        let coupling = SnowLiquidCoupling {
            liquid_temp_c: temp_c,
            snow_temp_c: -4.0,
            melt_rate: 1.0,
            thermal_conductance: 1.0,
            momentum_transfer: 0.35,
            stain_color: derive_stain_color(LiquidPreset::ArterialBlood, None),
            ..SnowLiquidCoupling::default()
        };

        for _ in 0..16 {
            CoupledStepper::step_frame(&mut fluid, &mut snow, &coupling).expect("coupled");
        }

        let after = snow.solver().read_particles().expect("after");
        let after_mass: f32 = after.iter().map(|p| snow.solver().particle_mass(p)).sum();
        let melted_mass = (initial_mass - after_mass).max(0.0);
        let removed_pts = initial_pts.saturating_sub(after.len());

        // Center top height of remaining snow within r < 0.06 m
        let center_top = after
            .iter()
            .filter(|p| p.position[0].hypot(p.position[1]) < 0.06)
            .map(|p| p.position[2])
            .fold(0.0f32, f32::max);

        // Verify snow > 8 cm beyond the farthest liquid particle stays strictly clean white (stain == 0.0)
        let l_pts = fluid.read_particles().expect("lpts");
        let max_liq_r = l_pts
            .iter()
            .map(|p| p.pos_mass[0].hypot(p.pos_mass[1]))
            .fold(0.0f32, f32::max);
        let frame = snow.frame().expect("frame");
        let pink_outer = frame
            .mesh
            .positions
            .iter()
            .zip(&frame.mesh.stain)
            .filter(|(pos, st)| pos[0].hypot(pos[1]) > max_liq_r + 0.08 && st[3] > 0.02)
            .count();

        (initial_pts, removed_pts, melted_mass, center_top, pink_outer)
    };

    let (init_w, rem_warm, mass_warm, top_warm, pink_warm) = run_thermal(37.0);
    let (_init_c, rem_cold, mass_cold, top_cold, _pink_cold) = run_thermal(0.5);

    println!(
        "thermal proof (init={init_w} pts): WARM 37C removed={rem_warm} melted_mass={mass_warm:.4}kg center_top={top_warm:.4}m outer_pink={pink_warm} | COLD 0.5C removed={rem_cold} melted_mass={mass_cold:.4}kg center_top={top_cold:.4}m"
    );
    assert!(
        rem_warm > rem_cold + 50 && mass_warm > mass_cold * 4.0 + 0.05,
        "37C blood must melt significantly more solid ice mass than 0.5C cold control (warm: {rem_warm} pts / {mass_warm:.4}kg vs cold: {rem_cold} pts / {mass_cold:.4}kg)"
    );
    assert!(
        top_warm + 0.015 < top_cold,
        "37C blood must melt a measurably deeper cavity than 0.5C control (warm top={top_warm:.4}m vs cold top={top_cold:.4}m)"
    );
    assert_eq!(
        pink_warm, 0,
        "tight capillary wicking must leave distant untouched snow strictly clean white (got {pink_warm} pink outer verts)"
    );
}