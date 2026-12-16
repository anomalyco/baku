//! Manufactured particle fields isolate transfer and transport from projection.
use ba_fluid_gpu::{
    DomainConfig, GpuParticle, GpuSimParams, LiquidConfig, LiquidPreset,
    collider::{Collider, ColliderShape, TriangleMeshData},
    gpu_context::GpuContext,
    liquid_solver::GpuLiquidSolver,
    shaders,
};
use wgpu::util::DeviceExt as _;

const DX: f32 = 1.0 / 16.0;
const ISOLATED: u32 = 1 << 22;
const PHASE: u32 = 0xabcd << 3;

fn domain() -> DomainConfig {
    let mut liquid = LiquidConfig::from_preset(LiquidPreset::Water);
    liquid.v6 = true;
    liquid.whitewater.enabled = false;
    liquid.enable_morton_sort = false;
    liquid.max_particles = 512;
    liquid.surface_tension = 0.;
    liquid.viscosity_iters = 0;
    liquid.pressure_iters = 0;
    liquid.flip_ratio = 0.;
    DomainConfig {
        domain_min: [0.; 3],
        domain_max: [1.; 3],
        resolution: [16; 3],
        fps: 100.,
        gravity: [0.; 3],
        max_substeps: 1,
        max_speed: 300.,
        liquid,
        ..Default::default()
    }
}

fn marker(x: f32, y: f32, z: f32) -> GpuParticle {
    let vol = DX.powi(3) / 8.;
    GpuParticle {
        pos_mass: [x * DX, y * DX, z * DX, 1000. * vol],
        vel_vol: [0., 0., 0., vol],
        c1_age: [0., 0., 0., 1.],
        c2_flags: [0., 0., 0., f32::from_bits(1 | PHASE)],
        ..Default::default()
    }
}

fn solver(domain: DomainConfig, markers: &[GpuParticle]) -> GpuLiquidSolver {
    let mut solver = GpuLiquidSolver::new(GpuContext::acquire().unwrap(), domain).unwrap();
    solver.append_particles(markers).unwrap();
    solver
}

// Read the impulse before a PIC transfer can damp relative motion or round
// a small momentum to zero on the fixed-point grid.
fn separate(markers: &[GpuParticle], dx: f32, dt: f32, sigma: f32) -> Vec<GpuParticle> {
    let ctx = GpuContext::acquire().unwrap();
    let n = markers.len() as u32;
    let params = GpuSimParams {
        grid_dims: [16, 16, 16, n],
        domain_min_dx: [0., 0., 0., dx],
        domain_max_inv_dx: [16. * dx, 16. * dx, 16. * dx, dx.recip()],
        gravity_dt: [0., 0., 0., dt],
        fluid_phys: [1000., 0., 0., sigma],
        bounds_flags: [(1 << 10) | (1 << 8), 0, 0, n],
        ..Default::default()
    };
    let buffer = |contents: &[u8]| {
        ctx.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents,
                usage: wgpu::BufferUsages::UNIFORM
                    | wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC,
            })
    };
    let buffers = [
        buffer(bytemuck::bytes_of(&params)),
        buffer(bytemuck::cast_slice(markers)),
        buffer(&vec![0; 8 * 4096 * 4]),
        buffer(&vec![0; 40 * markers.len()]),
        buffer(&[0; 16]),
    ];
    let module = ctx.create_shader("separation", shaders::SEPARATION);
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    for (entry, bindings, groups) in [
        ("clear_bins", &[0, 2][..], 256),
        ("bin_markers", &[0, 1, 2, 3, 4], n.div_ceil(128)),
        ("relax_markers", &[0, 1, 2, 3], n.div_ceil(128)),
    ] {
        let pipeline = ctx
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            });
        let bind = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(entry),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &bindings
                .iter()
                .map(|&binding| wgpu::BindGroupEntry {
                    binding,
                    resource: buffers[binding as usize].as_entire_binding(),
                })
                .collect::<Vec<_>>(),
        });
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(groups, 1, 1);
    }
    ctx.queue.submit([encoder.finish()]);
    ctx.read_buffer_typed(&buffers[1], markers.len()).unwrap()
}

#[test]
fn unequal_mass_star_preserves_center_with_different_overlap_degrees() {
    // Two leaves with one overlap each; the centre has two. Per-owner
    // averaging or equal displacement would give the cluster a net shift.
    let mut initial = [
        marker(7.84, 8., 8.),
        marker(8., 8., 8.),
        marker(8.23, 8., 8.),
    ];
    initial[0].pos_mass[3] *= 0.5;
    initial[2].pos_mass[3] *= 3.;
    let out = separate(&initial, DX, 0.01, 0.);
    let dx = |i: usize| (out[i].pos_mass[0] - initial[i].pos_mass[0]) / DX;
    assert!((dx(0) + (0.274625 - 0.16) / 3.).abs() < 2e-6);
    assert!((dx(2) - (0.274625 - 0.23) / 8.).abs() < 2e-6);
    assert!((dx(0) * 0.5 + dx(1) + dx(2) * 3.).abs() < 3e-6);
}

#[test]
fn jacobi_across_bin_boundary_preserves_mass_momentum_and_phase() {
    // Each close pair straddles two bins. Both ends must see the unmodified
    // gap. The other row supplies support but is outside the repulsion radius.
    let initial = [
        marker(7.9, 8., 8.),
        marker(8.1, 8., 8.),
        marker(7.9, 8.7, 8.),
        marker(8.1, 8.7, 8.),
    ];
    let mut s = solver(domain(), &initial);
    s.step_frame(0, 0., &[]).unwrap();
    let out = s.read_particles().unwrap();
    for (i, p) in out.iter().enumerate() {
        let sign = if i % 2 == 0 { -1. } else { 1. };
        assert!(
            (p.pos_mass[0] / DX - (8. + sign * 0.125 * 1.0985)).abs() < 2e-5,
            "{p:?}"
        );
        assert_eq!(p.pos_mass[1..], initial[i].pos_mass[1..]);
        assert_eq!(p.vel_vol, initial[i].vel_vol);
        assert_eq!(p.c2_flags[3].to_bits(), PHASE | 1);
    }
}

#[test]
fn separation_skips_empty_search_box_for_out_of_domain_marker() {
    let mut d = domain();
    d.boundaries = ba_fluid_gpu::BoundaryMask::all_closed();
    let p = marker(8., 8., 21.);
    let mut s = solver(d, &[p]);
    // Separation runs before the closed top clamps the appended marker.
    let stats = s.step_frame(0, 0., &[]).unwrap();
    let out = s.read_particles().unwrap();
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].c2_flags[3].to_bits(), ISOLATED | PHASE | 1);
    assert_eq!(out[0].pos_mass[..2], p.pos_mass[..2]);
    assert!((1. - DX..1.).contains(&out[0].pos_mass[2]));
    assert!(
        stats.step_ms < 1000.,
        "empty search took {} ms",
        stats.step_ms
    );
}

#[test]
fn isolated_marker_is_ballistic_without_wake_then_recouples() {
    let mut d = domain();
    d.gravity[2] = -10.;
    let mut drop = marker(9.3, 8., 8.);
    drop.vel_vol[0] = -0.75 * DX * d.fps;
    let mut s = solver(
        d,
        &[
            marker(7.75, 7.7, 8.),
            marker(8.25, 7.7, 8.),
            marker(7.75, 8.3, 8.),
            marker(8.25, 8.3, 8.),
            drop,
        ],
    );
    s.step_frame(0, 0., &[]).unwrap();
    let first = s.read_particles().unwrap();
    for p in &first[..4] {
        assert!(
            p.vel_vol[0].abs() < 1e-6,
            "isolated momentum leaked to grid: {p:?}"
        );
    }
    let p = first[4];
    assert_eq!(p.c2_flags[3].to_bits(), ISOLATED | PHASE | 1);
    assert_eq!(p.vel_vol[0], drop.vel_vol[0]);
    assert!((p.vel_vol[2] + 0.1).abs() < 1e-6);
    assert!((p.pos_mass[0] / DX - 8.55).abs() < 1e-5);
    s.step_frame(1, 0.01, &[]).unwrap();
    let next = s.read_particles().unwrap();
    assert_eq!(next[4].c2_flags[3].to_bits(), PHASE | 1);
    assert_eq!(next[4].vel_vol[3], drop.vel_vol[3]);
    assert!(next[..4].iter().any(|p| p.vel_vol[0] < -0.01));
}

#[test]
fn two_solitary_markers_reenter_p2g_on_their_first_neighbor() {
    let mut drop = marker(9.25, 8., 8.);
    drop.vel_vol[0] = -0.6 * DX * 100.;
    let mut s = solver(domain(), &[marker(8., 8., 8.), drop]);
    s.step_frame(0, 0., &[]).unwrap();
    let first = s.read_particles().unwrap();
    assert!(
        first
            .iter()
            .all(|p| p.c2_flags[3].to_bits() & ISOLATED != 0)
    );
    assert_eq!(first[0].vel_vol[0], 0.);
    s.step_frame(1, 0.01, &[]).unwrap();
    let next = s.read_particles().unwrap();
    assert!(next.iter().all(|p| p.c2_flags[3].to_bits() & ISOLATED == 0));
    assert!(next[0].vel_vol[0] < -0.1, "{next:?}");
}

#[test]
fn ballistic_sweep_respects_tessellated_volume_at_analytic_and_mesh_walls() {
    let mut wall: Collider = serde_json::from_value(serde_json::json!({
        "id":"wall", "shape":{"Plane":{"normal":[0,0,1],"offset":0.5}},
        "linear_velocity":[0,0,0], "angular_velocity":[0,0,0], "sticky":false, "enabled":true
    }))
    .unwrap();
    let mut drop = marker(7., 6., 10.);
    drop.vel_vol[2] = -4. * DX * 100.;
    for mesh in [false, true] {
        if mesh {
            wall.shape = ColliderShape::TriangleMesh(TriangleMeshData {
                vertices: vec![[0., 0., 0.5], [1., 0., 0.5], [0., 1., 0.5]],
                triangles: vec![[0, 1, 2]],
            });
        }
        for volume_factor in [1., 2.] {
            let mut p = drop;
            p.vel_vol[3] *= volume_factor;
            p.pos_mass[3] *= volume_factor;
            let mut s = solver(domain(), &[p]);
            s.step_frame(0, 0., std::slice::from_ref(&wall)).unwrap();
            let q = s.read_particles().unwrap()[0];
            let radius = (p.vel_vol[3] / 3.658_712_1).cbrt();
            assert!(
                (q.pos_mass[2] - 0.5 - radius).abs() < 0.001 * DX,
                "mesh={mesh}: {q:?}"
            );
            assert!(q.vel_vol[2].abs() < 1e-5, "{q:?}");
            assert_ne!(q.c2_flags[3].to_bits() & ISOLATED, 0);
        }
    }
}

fn lattice(mut initialize: impl FnMut(&mut GpuParticle, f32, f32, f32)) -> Vec<GpuParticle> {
    let mut out = Vec::new();
    for k in -2..=2 {
        for j in -2..=2 {
            for i in -2..=2 {
                let [x, y, z] = [i, j, k].map(|a| a as f32);
                let mut p = marker(8. + x, 8. + y, 8. + z);
                initialize(&mut p, x * DX, y * DX, z * DX);
                out.push(p);
            }
        }
    }
    out
}

#[test]
fn rk3_follows_rotation_without_feeding_chord_back_to_flip() {
    let w = 20.;
    let particles = lattice(|p, x, y, _| {
        p.vel_vol[0] = -w * y;
        p.vel_vol[1] = w * x;
        p.c0_wet[1] = -w;
        p.c1_age[0] = w;
    });
    // A distant obstacle forces the shared swept path instead of fused G2P.
    let wall: Collider = serde_json::from_value(serde_json::json!({
        "id":"distant", "shape":{"Sphere":{"center":[0.1,0.1,0.1],"radius":0.05}},
        "linear_velocity":[0,0,0], "angular_velocity":[0,0,0], "sticky":false, "enabled":true
    }))
    .unwrap();
    let mut d = domain();
    d.liquid.flip_ratio = 1.;
    let angle = w * d.frame_dt();
    for walls in [&[][..], std::slice::from_ref(&wall)] {
        let mut s = solver(d.clone(), &particles);
        s.step_frame(0, 0., walls).unwrap();
        let p = s.read_particles().unwrap()[63]; // one cell right of the axis
        assert!(
            (p.pos_mass[0] - (0.5 + DX * angle.cos())).abs() < 1e-5,
            "{p:?}"
        );
        assert!(
            (p.pos_mass[1] - (0.5 + DX * angle.sin())).abs() < 1e-5,
            "{p:?}"
        );
        assert!(
            p.vel_vol[0].abs() < 1e-5 && (p.vel_vol[1] - DX * w).abs() < 1e-5,
            "{p:?}"
        );
    }
}

#[test]
fn affine_scale_bounds_determinant_and_rank_one_shear() {
    let d = domain();
    let mut s = solver(
        d,
        &lattice(|p, x, y, z| {
            p.vel_vol[..3].copy_from_slice(&[300. * x, 300. * y, -300. * z]);
        }),
    );
    s.step_frame(0, 0., &[]).unwrap();
    let p = s.read_particles().unwrap()[62];
    let det = p.c0_wet[0] * p.c1_age[1] * p.c2_flags[2];
    assert!((-1e6..-999000.).contains(&det), "{p:?}");
    s.reset().unwrap();
    s.append_particles(&lattice(|p, _, y, z| p.vel_vol[0] = 800. * y + 400. * z))
        .unwrap();
    s.step_frame(0, 0., &[]).unwrap();
    let p = s.read_particles().unwrap()[62];
    let [_, a, b, _] = p.c0_wet;
    assert!(
        (a.hypot(b) - 600.).abs() < 0.01 && (a / b - 2.).abs() < 1e-4,
        "{p:?}"
    );

    // At 1 kHz both the input affine matrix and the gathered shear are
    // legal. A fixed 600/s bound on either side destroys this field.
    let mut fine = domain();
    fine.fps = 1000.;
    let mut s = solver(
        fine,
        &lattice(|p, _, y, _| {
            p.vel_vol[0] = 800. * y;
            p.c0_wet[1] = 800.;
        }),
    );
    s.step_frame(0, 0., &[]).unwrap();
    let p = s.read_particles().unwrap()[62];
    assert!((p.c0_wet[1] - 800.).abs() < 0.02, "{p:?}");
}

#[test]
fn coincident_bin_spans_workgroups_and_replays_exactly() {
    let initial = [marker(8., 8., 8.); 157];
    let mut s = solver(domain(), &initial);
    s.step_frame(0, 0., &[]).unwrap();
    let first = s.read_particles().unwrap();
    // Every pair has an opposite correction, including distance-zero ties.
    // All particles in this bin have the same number of neighbours.
    for axis in 0..3 {
        let delta = first.iter().map(|p| p.pos_mass[axis] - 0.5).sum::<f32>();
        assert!(
            delta.abs() < 1e-5,
            "unbalanced shifts on axis {axis}: {delta}"
        );
    }
    for p in &first {
        assert_ne!(&p.pos_mass[..3], &[0.5; 3]);
        assert_eq!(p.c2_flags[3].to_bits(), PHASE | 1);
    }
    s.reset().unwrap();
    s.append_particles(&initial).unwrap();
    s.step_frame(0, 0., &[]).unwrap();
    let replay = s.read_particles().unwrap();
    for (a, b) in first.iter().zip(replay) {
        assert_eq!(a.pos_mass, b.pos_mass);
    }
}

#[test]
fn underresolved_pair_pulls_together_without_accelerating_its_center() {
    let mut pair = [marker(7.7, 8., 8.), marker(8.3, 8., 8.)];
    pair[0].pos_mass[3] *= 0.5;
    pair[0].vel_vol[3] *= 0.5;
    let p = separate(&pair, DX, 0.01, 0.072);
    assert!(p[0].vel_vol[0] > 0. && p[1].vel_vol[0] < 0.);
    assert!((p[0].vel_vol[0] + 2. * p[1].vel_vol[0]).abs() < 1e-6);
}

#[test]
fn implicit_millimeter_pair_stays_bounded_and_switches_off_at_flat_support() {
    let h = 0.001;
    let dt = 1. / 675.;
    let mut pair = [marker(7.75, 8., 8.), marker(8.25, 8., 8.)];
    for p in &mut pair {
        for x in &mut p.pos_mass[..3] {
            *x *= h / DX;
        }
        p.vel_vol[3] = h * h * h / 8.;
        p.pos_mass[3] = 1000. * p.vel_vol[3];
    }
    // The stronger spring is above the explicit stability limit even
    // after accounting for missing support. Neither solve should cross.
    for sigma in [0.072, 0.72] {
        let out = separate(&pair, h, dt, sigma);
        let relative = out[0].vel_vol[0] - out[1].vel_vol[0];
        assert!(relative > 0. && relative * dt < 0.5 * h, "{out:?}");
        assert_eq!(out[0].vel_vol[0], -out[1].vel_vol[0]);
    }
    // Add support at one endpoint only: the *whole edge* must switch off.
    let mut third = pair[0];
    third.pos_mass[0] -= 0.55 * h;
    third.vel_vol[3] *= 2.;
    third.pos_mass[3] *= 2.;
    let out = separate(&[pair[0], pair[1], third], h, dt, 0.072);
    assert_eq!(out[1].vel_vol[0], 0., "{out:?}");
}
