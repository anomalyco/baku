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
    assert!(
        frame.mesh.glaze.is_empty(),
        "uncoupled snow must emit zero glaze"
    );
    assert_eq!(
        snow.solver().read_coupling_stats().expect("stats").overlap_bytes,
        0,
        "uncoupled snow must allocate zero overlap bytes"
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
    let encoded = cache::encode_v2(&frame).expect("encode bsnow with stain");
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
fn water_domain(min: [f32; 3], max: [f32; 3], res: [u32; 3]) -> DomainConfig {
    DomainConfig {
        domain_min: min,
        domain_max: max,
        resolution: res,
        fps: 24.0,
        liquid: LiquidConfig::from_preset(LiquidPreset::Water),
        ..DomainConfig::default()
    }
}

fn live_liquid_mass(fluid: &FluidSession) -> (usize, f64) {
    let pts = fluid.read_particles().expect("read liquid particles");
    let mut count = 0usize;
    let mut mass = 0.0_f64;
    for p in &pts {
        if (p.c2_flags[3].to_bits() & 1) != 0 && p.pos_mass[3] > 0.0 {
            count += 1;
            mass += f64::from(p.pos_mass[3]);
        }
    }
    (count, mass)
}

fn snow_ice_mass(snow: &SnowSession) -> f64 {
    snow.solver()
        .read_particles()
        .expect("read snow particles")
        .iter()
        .map(|p| f64::from(snow.solver().particle_mass(p)))
        .sum()
}

#[test]
fn porous_infiltration_absorbs_liquid_into_unsaturated_snow() {
    let ctx = GpuContext::acquire().expect("gpu");
    let mut snow = make_snow_pad(
        Arc::clone(&ctx),
        [-0.45, -0.45, -0.05],
        [0.45, 0.45, 0.60],
        [-0.32, -0.32, 0.0],
        [0.32, 0.32, 0.20],
        Some(0.0),
    );
    let ice_0 = snow_ice_mass(&snow);

    // Drop a moderate 0.52 L sphere of 2 C clear water (r = 0.05 m) onto a
    // 20 cm deep unsaturated packed snowpack (porosity ~72%).
    let domain = water_domain([-0.4, -0.4, 0.0], [0.4, 0.4, 0.56], [40, 40, 28]);
    let mut fluid = FluidSession::new();
    fluid.init_domain(domain).expect("init domain");
    fluid
        .add_obstacle(plane_collider("floor", 0.0))
        .expect("floor");
    fluid
        .add_emitter(make_emitter(
            "water_drop",
            LiquidEmitterShape::Sphere {
                center: [0.0, 0.0, 0.30],
                radius: 0.05,
            },
            [0.0, 0.0, -0.6],
            false,
            0,
            Some(0),
        ))
        .expect("emitter");

    let cfg = SnowLiquidCoupling {
        liquid_temp_c: 2.0,
        snow_temp_c: -4.0,
        momentum_transfer: 0.25,
        ..SnowLiquidCoupling::default()
    };

    // Step frame 1 (sphere is still mid-air above z=0.20) to measure exact emitted liquid mass.
    CoupledStepper::step_frame(&mut fluid, &mut snow, &cfg).expect("step 1");
    let (live_1, free_1) = live_liquid_mass(&fluid);
    let st_1 = snow.solver().read_coupling_stats().expect("stats 1");
    let ice_1 = snow_ice_mass(&snow);
    let total_1 = ice_1 + free_1 + st_1.pore_liquid_mass_kg + st_1.glaze_mass_kg;
    assert!(free_1 > 0.1, "expected emitted liquid mass > 0.1 kg, got {free_1}");

    // Step 15 more frames (~0.625 s) so the water lands and infiltrates into snow pores.
    for _ in 0..15 {
        CoupledStepper::step_frame(&mut fluid, &mut snow, &cfg).expect("step");
    }

    let (live_end, free_end) = live_liquid_mass(&fluid);
    let st_end = snow.solver().read_coupling_stats().expect("stats end");
    let ice_end = snow_ice_mass(&snow);
    let total_end = ice_end + free_end + st_end.pore_liquid_mass_kg + st_end.glaze_mass_kg;
    let absorbed_frac = 1.0 - (free_end / free_1.max(1e-9));
    let rel_mass_err = (total_end - total_1).abs() / total_1.max(1e-9);

    println!(
        "infiltration proof: ice_0={ice_0:.4} ice_end={ice_end:.4} free {free_1:.4}kg({live_1}) -> {free_end:.4}kg({live_end}) absorbed={:.1}% pore={:.4}kg glaze={:.4}kg max_Sw={:.3} wet_cells={} total_err={:.4}%",
        absorbed_frac * 100.0,
        st_end.pore_liquid_mass_kg,
        st_end.glaze_mass_kg,
        st_end.max_saturation,
        st_end.wet_cells,
        rel_mass_err * 100.0,
    );

    assert!(
        absorbed_frac > 0.65,
        "unsaturated porous snow must absorb most of the poured liquid instead of floating a jelly pancake (absorbed {:.1}%)",
        absorbed_frac * 100.0
    );
    assert!(
        st_end.pore_liquid_mass_kg > 0.5 * free_1 && st_end.max_saturation > 0.20,
        "absorbed liquid must raise snow pore-water mass and saturation S_w (pore={:.4}, max_Sw={:.3})",
        st_end.pore_liquid_mass_kg,
        st_end.max_saturation
    );
    assert!(
        rel_mass_err < 0.01,
        "total water + ice + glaze mass must be conserved within 1% (total_1={total_1:.5}, total_end={total_end:.5}, err={:.3}%)",
        rel_mass_err * 100.0
    );

    // Clear water must darken via S_w (wetness) and deposit zero pigment stain.
    let ws = snow.solver().read_wet_stain().expect("wet stain");
    let max_stain = ws.iter().map(|v| v[1]).fold(0.0f32, f32::max);
    let max_wet = ws.iter().map(|v| v[0]).fold(0.0f32, f32::max);
    assert!(max_wet > 0.20, "clear water must wet snow particles (max_wet={max_wet})");
    assert!(
        max_stain < 0.01,
        "clear water must not deposit opaque pigment stain (max_stain={max_stain})"
    );
}

#[test]
fn temperature_spectrum_physics() {
    let ctx = GpuContext::acquire().expect("gpu");

    struct Outcome {
        melted_kg: f64,
        glaze_kg: f64,
        pore_kg: f64,
        max_sw: f32,
        max_glaze_frac: f32,
        max_mesh_glaze: f32,
        max_stain: f32,
        max_red_ratio: f32,
        center_top_m: f32,
        max_compaction: f32,
    }

    let run_case = |preset: LiquidPreset, temp_c: f32, snow_temp_c: f32| -> Outcome {
        let mut snow = make_snow_pad(
            Arc::clone(&ctx),
            [-0.45, -0.45, -0.05],
            [0.45, 0.45, 0.55],
            [-0.32, -0.32, 0.0],
            [0.32, 0.32, 0.22],
            Some(0.0),
        );
        let ice_0 = snow_ice_mass(&snow);

        let domain = DomainConfig {
            domain_min: [-0.4, -0.4, 0.0],
            domain_max: [0.4, 0.4, 0.54],
            resolution: [36, 36, 26],
            fps: 24.0,
            liquid: LiquidConfig::from_preset(preset),
            ..DomainConfig::default()
        };
        let mut fluid = FluidSession::new();
        fluid.init_domain(domain).expect("init domain");
        fluid
            .add_obstacle(plane_collider("floor", 0.0))
            .expect("floor");
        fluid
            .add_emitter(make_emitter(
                "pour",
                LiquidEmitterShape::Jet {
                    origin: [0.0, 0.0, 0.32],
                    direction: [0.0, 0.0, -1.0],
                    radius: 0.032,
                },
                [0.0, 0.0, -1.0],
                true,
                0,
                Some(8),
            ))
            .expect("emitter");

        let cfg = SnowLiquidCoupling {
            liquid_temp_c: temp_c,
            snow_temp_c,
            melt_rate: 1.0,
            thermal_conductance: 1.0,
            momentum_transfer: 0.20,
            stain_color: derive_stain_color(preset, None),
            ..SnowLiquidCoupling::default()
        };

        for _ in 0..18 {
            CoupledStepper::step_frame(&mut fluid, &mut snow, &cfg).expect("coupled step");
        }

        let after = snow.solver().read_particles().expect("after");
        let ice_end: f64 = after
            .iter()
            .map(|p| f64::from(snow.solver().particle_mass(p)))
            .sum();
        let center_top_m = after
            .iter()
            .filter(|p| p.position[0].hypot(p.position[1]) < 0.025)
            .map(|p| p.position[2])
            .fold(0.0f32, f32::max);
        let max_compaction = after
            .iter()
            .filter(|p| p.position[0].hypot(p.position[1]) < 0.10)
            .map(|p| p.compaction)
            .fold(0.0f32, f32::max);
        let st = snow.solver().read_coupling_stats().expect("stats");
        let ws = snow.solver().read_wet_stain().expect("ws");
        let max_stain = ws.iter().map(|v| v[1]).fold(0.0f32, f32::max);
        let max_red_ratio = ws
            .iter()
            .filter(|v| v[1] > 0.25)
            .map(|v| v[2] / v[3].max(0.01))
            .fold(0.0f32, f32::max);
        let frame = snow.frame().expect("frame");
        let max_mesh_glaze = frame.mesh.glaze.iter().copied().fold(0.0f32, f32::max);
        if max_mesh_glaze > 0.01 {
            let enc = cache::encode_v2(&frame).expect("encode glaze");
            let dec = cache::decode(&enc).expect("decode glaze");
            assert_eq!(dec.mesh.glaze.len(), frame.mesh.glaze.len());
            let err = frame
                .mesh
                .glaze
                .iter()
                .zip(&dec.mesh.glaze)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(err < 0.01, "bsnow glaze roundtrip error too high: {err}");
        }
        Outcome {
            melted_kg: (ice_0 - ice_end).max(0.0),
            glaze_kg: st.glaze_mass_kg,
            pore_kg: st.pore_liquid_mass_kg,
            max_sw: st.max_saturation,
            max_glaze_frac: st.max_glaze_frac,
            max_mesh_glaze,
            max_stain,
            max_red_ratio,
            center_top_m,
            max_compaction,
        }
    };

    let freeze = run_case(LiquidPreset::Water, -2.0, -6.0);
    let cold = run_case(LiquidPreset::Water, 2.0, -4.0);
    let warm = run_case(LiquidPreset::ArterialBlood, 37.0, -4.0);
    let boil = run_case(LiquidPreset::Water, 98.0, -4.0);

    for (label, o) in [
        ("FREEZE -2C", &freeze),
        ("COLD    2C", &cold),
        ("WARM   37C", &warm),
        ("BOIL   98C", &boil),
    ] {
        println!(
            "spectrum {label}: melted={:.4}kg glaze={:.4}kg pore={:.4}kg max_Sw={:.3} max_phi_g={:.4} mesh_glaze={:.3} stain={:.3} R/G={:.1} center_top={:.4}m max_comp={:.3}",
            o.melted_kg,
            o.glaze_kg,
            o.pore_kg,
            o.max_sw,
            o.max_glaze_frac,
            o.max_mesh_glaze,
            o.max_stain,
            o.max_red_ratio,
            o.center_top_m,
            o.max_compaction,
        );
    }

    // 1. Freezing (-2 C) forms refrozen ice glaze with near-zero melt.
    assert!(
        freeze.glaze_kg > 0.005 && freeze.max_glaze_frac > 0.005 && freeze.max_mesh_glaze > 0.02,
        "-2 C liquid on cold snow must form refrozen ice glaze (glaze={:.5}kg, phi_g={:.4}, mesh={:.3})",
        freeze.glaze_kg,
        freeze.max_glaze_frac,
        freeze.max_mesh_glaze
    );
    assert!(
        freeze.melted_kg < 0.001,
        "-2 C liquid must not melt snow (melted={:.5}kg)",
        freeze.melted_kg
    );

    // 2. Cold (2 C) infiltrates & wets/compacts without significant melting.
    assert!(
        cold.pore_kg > 0.05 && cold.max_sw > 0.25,
        "2 C water must infiltrate snow pores (pore={:.4}kg, max_Sw={:.3})",
        cold.pore_kg,
        cold.max_sw
    );
    assert!(
        cold.max_stain < 0.01,
        "2 C clear water must not deposit pigment stain (got {:.3})",
        cold.max_stain
    );
    assert!(
        cold.melted_kg < warm.melted_kg * 0.20,
        "2 C water must melt far less ice than 37 C blood (cold={:.4}kg vs warm={:.4}kg)",
        cold.melted_kg,
        warm.melted_kg
    );

    // 3. Warm (37 C blood) infiltrates + melts measurable cavity + stains crimson.
    assert!(
        warm.melted_kg > 0.05 && warm.max_stain > 0.35 && warm.max_red_ratio > 3.0,
        "37 C blood must melt ice and stain deep crimson (melted={:.4}kg, stain={:.3}, R/G={:.1})",
        warm.melted_kg,
        warm.max_stain,
        warm.max_red_ratio
    );
    assert!(
        warm.center_top_m + 0.01 < cold.center_top_m,
        "37 C blood must carve deeper than 2 C water (warm={:.4}m vs cold={:.4}m)",
        warm.center_top_m,
        cold.center_top_m
    );

    // 4. Boiling (98 C water) melts dramatically more ice & bores deeper than 37 C!
    assert!(
        boil.melted_kg > warm.melted_kg * 1.8,
        "98 C boiling water must melt dramatically more ice than 37 C blood (boil={:.4}kg vs warm={:.4}kg)",
        boil.melted_kg,
        warm.melted_kg
    );
    assert!(
        boil.center_top_m + 0.015 < warm.center_top_m || boil.center_top_m < 0.025,
        "98 C boiling water must bore deeper than 37 C blood (boil={:.4}m vs warm={:.4}m)",
        boil.center_top_m,
        warm.center_top_m
    );
}

#[test]
fn fluid_vram_budget_has_no_arbitrary_4gib_cap_and_reports_min_cell_size() {
    use ba_fluid_gpu::config::{MemoryBudgetConfig, format_min_cell_hint, min_cell_size_for_binding};
    assert!(MemoryBudgetConfig::default().is_auto());
    // A ~5+ GB outdoor domain (e.g. 340x340x340 = 39.3M cells) must NOT be
    // rejected by a hardcoded 4 GiB cap during CPU config validation.
    let big = DomainConfig {
        domain_min: [-6.0, -6.0, 0.0],
        domain_max: [6.0, 6.0, 12.0],
        resolution: [340, 340, 340],
        ..DomainConfig::default()
    };
    assert!(big.estimate_vram_bytes() > 4 * 1024 * 1024 * 1024);
    big.validate()
        .expect("default auto VRAM budget must not enforce an arbitrary 4 GiB cap");

    // Verify min_cell_size_for_binding gives an exact uniform cell size that fits.
    let limit = 2_147_483_647_u64;
    let dx = min_cell_size_for_binding([-5.0, -5.0, 0.0], [5.0, 5.0, 4.0], 32, limit, true);
    let nx = (10.0 / dx).ceil() as u128 + 1;
    let ny = (10.0 / dx).ceil() as u128 + 1;
    let nz = (4.0 / dx).ceil() as u128 + 1;
    assert!(nx * ny * nz * 32 <= u128::from(limit));
    let hint = format_min_cell_hint([-5.0, -5.0, 0.0], [5.0, 5.0, 4.0], 32, limit, true);
    assert!(hint.contains("smallest uniform cell size"));
}