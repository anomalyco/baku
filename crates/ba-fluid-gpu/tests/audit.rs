//! Adversarial session and cache cases from the fluid audit.
use ba_fluid_gpu::{
    DomainConfig, LiquidPreset, LiquidRecipe,
    bench_scene::{ScenarioPreset, build_scenario},
    gpu_context::GpuContext,
    sequence::{Layer, Output, Sequence},
    session::FluidSession,
    shallow_water::ShallowWaterConfig,
    sparse_grid::SparseBrickGrid,
    types::GpuParticle,
};

#[test]
fn lake_reset_and_scheduled_sources() {
    let mut d = DomainConfig {
        resolution: [16; 3],
        domain_min: [-1.; 3],
        domain_max: [1.; 3],
        fps: 60.,
        ..Default::default()
    };
    d.liquid.max_particles = 10000;
    d.liquid.narrow_band = Some(true);
    d.liquid.whitewater.enabled = false;
    let mut s = FluidSession::new();
    s.init_domain(d).unwrap();
    s.attach_shallow_water(ShallowWaterConfig {
        resolution: [64; 2],
        ..Default::default()
    })
    .unwrap();
    let mut e = build_scenario(ScenarioPreset::BloodSpray, [16; 3], 10000)
        .liquid_emitters
        .remove(0);
    e.start_frame = 0;
    e.enabled = false;
    e.shape = ba_fluid_gpu::emitter::LiquidEmitterShape::Sphere {
        center: [0., 0., 0.],
        radius: 0.2,
    };
    let mut future = e.clone();
    future.id = "future".into();
    future.start_frame = 5;
    future.end_frame = Some(7);
    future.enabled = true;
    s.add_emitter(e).unwrap();
    s.add_emitter(future.clone()).unwrap();
    let first = s
        .step_frame()
        .unwrap()
        .shallow_water
        .unwrap()
        .max_wave_amplitude_m;
    eprintln!("disabled/future splash amplitude={first}");
    assert!(first < 1e-6);
    s.clear_emitters();
    future.start_frame = 0;
    s.add_emitter(future).unwrap();
    s.reset().unwrap();
    assert!(s.band_summary().is_none());
    let crest = |s: &mut FluidSession| {
        s.step_frame()
            .unwrap()
            .shallow_water
            .unwrap()
            .max_wave_amplitude_m
    };
    let a = crest(&mut s);
    assert!(a > 0.01);
    for _ in 0..3 {
        crest(&mut s);
    }
    s.reset().unwrap();
    assert_eq!(a, crest(&mut s));
}

#[test]
fn ballistic_no_mesh_round_trip() {
    let mut scene = build_scenario(ScenarioPreset::BloodSpray, [96, 96, 80], 200000);
    scene.domain.liquid.whitewater.velocity_threshold = 0.3;
    scene.domain.liquid.whitewater.crest_threshold = 0.005;
    let mut s = FluidSession::new();
    s.init_domain(scene.domain).unwrap();
    s.add_emitter(scene.liquid_emitters[0].clone()).unwrap();
    let mut second = scene.liquid_emitters[0].clone();
    second.id = "counterflow".into();
    second.shape = ba_fluid_gpu::emitter::LiquidEmitterShape::Jet {
        origin: [0.7, 0., 1.05],
        direction: [-0.95, 0., 0.31],
        radius: 0.12,
    };
    second.initial_velocity[0] *= -1.;
    s.add_emitter(second).unwrap();
    let mut seq = Sequence::new(
        &s,
        1,
        7,
        Output {
            no_mesh: true,
            ..Default::default()
        },
    )
    .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let mut n = Vec::new();
    for f in 1..=7 {
        s.step_frame().unwrap();
        n.push(s.read_whitewater().unwrap().len());
        seq.capture(&mut s, Layer::Liquid, f, Some(dir.path()))
            .unwrap();
    }
    eprintln!("embedded counts={n:?}");
    assert!(n.iter().sum::<usize>() > 0);
    seq.seal(dir.path()).unwrap();
    let take = Sequence::open(dir.path()).unwrap();
    assert!(take.embedded_spray() && take.foam.is_none());
    for f in (1..=7).rev() {
        assert_eq!(
            take.load(dir.path(), Layer::Spray, f)
                .unwrap()
                .mesh
                .vertex_count(),
            n[f as usize - 1] * ba_fluid_gpu::sequence::Surface::DROPLET_VERTICES
        );
        assert_eq!(
            take.load_spray_points(dir.path(), f)
                .unwrap()
                .mesh
                .vertex_count(),
            n[f as usize - 1]
        );
    }
}

/// A stale overflow must not hide a subsequent complete sparse set.
/// Bit zero is the shared live flag; a normal float with only metadata
/// is not an active parcel. Keep unrelated diagnostic bits intact.
#[test]
fn sparse_liveness_and_overflow_are_current() {
    let ctx = GpuContext::acquire().unwrap();
    let mut d = DomainConfig {
        resolution: [32; 3],
        domain_min: [0.; 3],
        domain_max: [1.; 3],
        ..Default::default()
    };
    LiquidRecipe::from_preset(LiquidPreset::Water).apply(&mut d);
    d.memory_budget.max_sparse_bricks = 10;
    let make = |size| {
        ctx.device.create_buffer(&wgpu::BufferDescriptor {
            size,
            label: None,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    };
    let counter = make(64);
    let particles = make(80);
    let grid = SparseBrickGrid::new(ctx.clone(), &d, &counter).unwrap();
    let run = |word, x| {
        let p = GpuParticle {
            pos_mass: [x, x, x, 1.],
            c2_flags: [0., 0., 0., f32::from_bits(word)],
            ..Default::default()
        };
        ctx.queue
            .write_buffer(&particles, 0, bytemuck::bytes_of(&p));
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        grid.encode_update_liquid(&mut enc, &particles, 1);
        ctx.queue.submit([enc.finish()]);
        let v = ctx.read_buffer_typed::<u32>(&counter, 8).unwrap();
        (v[4], v[5])
    };
    ctx.queue.write_buffer(&counter, 20, &2u32.to_le_bytes());
    let a = run(0x3f80_0001, 0.4);
    let b = run(0x3f80_0001, 0.01);
    let c = run(0x3f80_0000, 0.01);
    eprintln!("sparse full,corner,inactive={a:?} {b:?} {c:?}");
    assert_eq!((a, b, c), ((27, 6), (8, 2), (0, 2)));
}
