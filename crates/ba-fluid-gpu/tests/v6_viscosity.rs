//! Isolate the MAC stress operator from projection and particle transfers.
use ba_fluid_gpu::{GpuSimParams, gpu_context::GpuContext};
use bytemuck::{bytes_of, cast_slice};
use half::f16;
use wgpu::{BufferUsages, util::DeviceExt as _};

const N: usize = 8;
const F: usize = (N + 1) * (N + 1) * (N + 1);
fn face(x: usize, y: usize, z: usize) -> usize {
    x + (N + 1) * (y + (N + 1) * z)
}

struct Grid {
    sim: GpuSimParams,
    v: Vec<[f32; 4]>,
    sdf: Vec<[f32; 4]>,
    wall: Vec<[f32; 4]>,
    tail: Vec<[u32; 4]>,
}

impl Grid {
    fn new(mu: f32) -> Self {
        Self {
            sim: GpuSimParams {
                grid_dims: [N as u32, N as u32, N as u32, 0],
                domain_min_dx: [0., 0., 0., 1.],
                domain_max_inv_dx: [0., 0., 0., 1.],
                gravity_dt: [0., 0., 0., 1.],
                fluid_phys: [1., 0., mu, 0.],
                rheology: [1., 0., 0., 100.],
                ..Default::default()
            },
            v: vec![[0.; 4]; F],
            sdf: vec![[0., 0., 1., 20.]; N * N * N],
            wall: vec![[0.; 4]; N * N * N],
            tail: Vec::new(),
        }
    }

    fn run(&self, iterations: u32) -> Vec<[f32; 4]> {
        let ctx = GpuContext::acquire().unwrap();
        let shader = ctx.create_shader("viscous", ba_fluid_gpu::shaders::VISCOUS);
        let make = |contents| {
            ctx.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents,
                    usage: BufferUsages::STORAGE | BufferUsages::UNIFORM | BufferUsages::COPY_SRC,
                })
        };
        // Poison the old pressure stencil and the pre-projection velocities.
        let mut fixed = vec![[0xdeadbeef_u32; 4]; 2 * F];
        fixed.extend_from_slice(&self.tail);
        let mut source = vec![[99_f32; 4]; F];
        for (i, v) in self.v.iter().enumerate() {
            source[i][3] = if self.tail.is_empty() {
                v[3]
            } else {
                let density = self.sim.densities[usize::from(self.tail[i][1] != 0)];
                f32::from_bits(
                    u32::from(f16::from_f32(v[3]).to_bits())
                        | u32::from(f16::from_f32(density).to_bits()) << 16,
                )
            };
        }
        let bricks = (N + 1).div_ceil(8);
        let buffers = [
            make(bytes_of(&self.sim)),
            make(cast_slice(&self.v)),
            make(cast_slice(&source)),
            make(cast_slice(&fixed)),
            make(cast_slice(&self.sdf)),
            make(cast_slice(&self.wall)),
            make(&vec![0; 28 + 12 * bricks.pow(3)]),
            ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: 12,
                usage: BufferUsages::STORAGE | BufferUsages::INDIRECT,
                mapped_at_creation: false,
            }),
        ];
        let build = |entry, slots: &[usize]| {
            let pipeline = ctx
                .device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: None,
                    module: &shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                });
            let bind = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(entry),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &slots
                    .iter()
                    .map(|&i| wgpu::BindGroupEntry {
                        binding: i as u32,
                        resource: buffers[i].as_entire_binding(),
                    })
                    .collect::<Vec<_>>(),
            });
            (pipeline, bind)
        };
        let freeze = build("freeze", &[0, 1, 3, 4, 6]);
        let size = build("size_bricks", &[6, 7]);
        let start = build("start", &[0, 1, 2, 3, 4, 5, 6]);
        let beta = build("beta", &[6, 7]);
        let direction = build("direction", &[0, 2, 3, 6]);
        let apply = build("apply_matrix", &[0, 1, 2, 3, 4, 5, 6]);
        let alpha = build("alpha", &[6, 7]);
        let update = build("update", &[0, 1, 2, 3, 6]);
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            let mut run = |(pipeline, bind): &(wgpu::ComputePipeline, wgpu::BindGroup),
                           count: u32| {
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, bind, &[]);
                if count == 0 {
                    pass.dispatch_workgroups_indirect(&buffers[7], 0);
                } else {
                    pass.dispatch_workgroups(count, count, count);
                }
            };
            run(&freeze, bricks as u32);
            run(&size, 1);
            run(&start, 0);
            for k in 0..iterations {
                run(&beta, 1);
                if k > 0 {
                    run(&direction, 0);
                }
                run(&apply, 0);
                run(&alpha, 1);
                run(&update, 0);
            }
        }
        ctx.queue.submit([encoder.finish()]);
        if !self.tail.is_empty() {
            let after = ctx
                .read_buffer_typed::<[u32; 4]>(&buffers[3], 3 * F)
                .unwrap();
            assert_eq!(&after[2 * F..], &self.tail);
        }
        let residual = ctx.read_buffer_typed::<[f32; 4]>(&buffers[2], F).unwrap();
        for (i, f) in residual.iter().enumerate() {
            assert_eq!(f[3].to_bits(), source[i][3].to_bits());
        }
        ctx.read_buffer_typed(&buffers[1], F).unwrap()
    }
}

#[test]
fn free_rigid_motion_and_shear_dissipation() {
    let mut g = Grid::new(5000.);
    for z in 2..6 {
        for y in 2..6 {
            for x in 2..6 {
                let i = face(x, y, z);
                g.v[i][3] = 1.;
                for f in [i, face(x + 1, y, z)] {
                    g.v[f][0] = 3.5 - y as f32;
                }
                for f in [i, face(x, y + 1, z)] {
                    g.v[f][1] = x as f32 - 3.5;
                }
                for f in [i, face(x, y, z + 1)] {
                    g.v[f][2] = 0.75;
                }
            }
        }
    }
    // Rigid spin plus translation, surrounded by stagnant air. Every
    // symmetric strain is exactly zero; scalar diffusion fails this test.
    assert_eq!(g.run(17), g.v);
    for v in &mut g.v {
        v[1] = 0.;
        v[2] = 0.;
    }
    let out = g.run(32);
    let energy = |field: &[[f32; 4]]| -> f32 {
        let mut sum = 0.;
        for (i, v) in g.v.iter().enumerate().filter(|(_, v)| v[3] > 0.) {
            for (a, j) in [1, N + 1, (N + 1) * (N + 1)].into_iter().enumerate() {
                sum += v[3] * (field[i][a].powi(2) + field[i + j][a].powi(2));
            }
        }
        sum
    };
    let ratio = energy(&out) / energy(&g.v);
    eprintln!("V6 shear kinetic energy fraction at mu=5000: {ratio:.6}");
    assert!((0.25..0.8).contains(&ratio), "energy ratio {ratio}");
    assert!(out.iter().any(|v| v[1].abs() > 0.1), "missing cross stress");
}

#[test]
fn mixed_normal_stress_matches_backward_euler() {
    let mut g = Grid::new(0.);
    g.sim.densities = [1., 2., 1., 1.];
    g.sim.viscosities = [0.125, 0.5, 0., 0.];
    g.sim.exponents = [1.; 4];
    g.tail = vec![[0x12345678, 0, 0, 0]; F];
    for x in [2, 5] {
        let i = face(x, 3, 4);
        g.v[i] = [-1., 0., 0., 1.];
        g.v[i + 1][0] = 1.;
    }
    g.tail[face(5, 3, 4)][1] = 262144;
    let out = g.run(31);
    // Each isolated cell has two half-mass faces and one 2*mu normal
    // stress, so the antisymmetric mode decays by 1/(1+8*mu/rho).
    for (x, expected) in [(2, 0.5), (5, 1. / 3.)] {
        let i = face(x, 3, 4);
        assert!((out[i][0] + expected).abs() < 1e-5);
        assert!((out[i + 1][0] - expected).abs() < 1e-5);
    }
}

#[test]
fn translating_solid_drives_tangential_flow() {
    let mut g = Grid::new(0.5);
    for z in 0..N {
        for x in 0..N {
            let cell = x + N * N * z;
            g.sdf[cell] = [0., 1., 0., -0.5];
            g.wall[cell][0] = 1.;
            g.v[face(x, 1, z)][3] = 1.;
        }
    }
    let out = g.run(48);
    // Half-cell no-slip: m=1, wall coefficient 2*mu=1; air above.
    assert!((out[face(4, 1, 4)][0] - 0.5).abs() < 1e-5);
    assert_eq!(out[face(4, 1, 4)][1], 0.);
}

#[test]
fn mixed_edge_has_one_shared_shear_stress() {
    let mut g = Grid::new(0.);
    g.sim.densities = [1., 2., 1., 1.];
    g.sim.viscosities = [0.125, 0.5, 0., 0.];
    g.sim.exponents = [1.; 4];
    g.tail = vec![[0x12345678, 0, 0, 0]; F];
    // Four wet cells surrounding a single xy edge. Manufacture the
    // projected input from a known solution with unit shear and zero
    // normal strains. The harmonic mean of 1/8 and 1/2 is 1/5.
    for x in 3..=5 {
        g.v[face(x, 3, 4)][0] = -0.5;
        g.v[face(x, 4, 4)][0] = 0.5;
        if x < 5 {
            g.v[face(x, 3, 4)][3] = 1.;
            g.v[face(x, 4, 4)][3] = 1.;
            g.tail[face(x, 4, 4)][1] = 262144;
        }
    }
    let expected = g.v.clone();
    // Equal and opposite tractions divided by each face's mass.
    g.v[face(4, 3, 4)][0] -= 0.2;
    g.v[face(4, 4, 4)][0] += 0.2 / 2.;
    g.v[face(3, 4, 4)][1] -= 0.2 / 1.5;
    g.v[face(4, 4, 4)][1] += 0.2 / 1.5;
    let out = g.run(48);
    for (a, b) in out.iter().flatten().zip(expected.iter().flatten()) {
        assert!((a - b).abs() < 1e-5, "{a} != {b}");
    }
}

#[test]
fn sub_iso_diagonal_sheet_transmits_symmetric_shear() {
    let mut g = Grid::new(0.25);
    // Two tiny deposits on opposite corners of the xy edge. Both
    // below pressure's iso, but all four edge velocities have mass.
    for p in [3, 4] {
        g.v[face(p, p, 4)][3] = 0.03125;
        for x in p..=p + 1 {
            g.v[face(x, p, 4)][0] = p as f32 - 3.5;
        }
    }
    let expected = g.v.clone();
    // Unit strain, occupied edge fraction V/2, each face mass V/2.
    for (x, y, a, sign) in [(4, 3, 0, -1.), (4, 4, 0, 1.), (3, 4, 1, -1.), (4, 4, 1, 1.)] {
        g.v[face(x, y, 4)][a] += sign * 0.25;
    }
    let out = g.run(12);
    for (a, b) in out.iter().flatten().zip(expected.iter().flatten()) {
        assert!((a - b).abs() < 1e-5, "{a} != {b}");
    }
}

#[test]
fn oblique_cut_reduces_inertial_mass() {
    let mut g = Grid::new(0.25);
    // The left side of this single wet cell is cut through the
    // midpoint. Its dual mass scales with the UNORM8 open area.
    let i = face(4, 4, 4);
    g.sdf[3 + N * (4 + N * 4)] = [-0.6, 0.8, 0., 0.3];
    g.v[i][3] = 0.375;
    g.v[i + 1][0] = 1.;
    let out = g.run(8);
    let area = 128. / 255.;
    let diff = 1. / (1. + 4. * 0.25 * (1. + 1. / area));
    assert!((out[i + 1][0] - out[i][0] - diff).abs() < 1e-5);
    assert!((area * out[i][0] + out[i + 1][0] - 1.).abs() < 1e-5);
}

#[test]
fn sealed_cut_uses_wall_speed_without_preprojection() {
    let mut g = Grid::new(0.002);
    let i = face(4, 4, 4);
    let left = 3 + N * (4 + N * 4);
    // Both centers are outside, but the plane seals the face.
    g.sdf[left] = [-1., 0., 0., 0.25];
    g.wall[left][0] = 1.;
    g.v[i] = [7., 0., 0., 1.];
    let out = g.run(2);
    // The opposite half-mass face is pulled by 2*mu times the
    // difference from the wall, not from the stale sealed sample.
    assert!((out[i + 1][0] - 0.008 / 1.008).abs() < 1e-6);
}

#[test]
fn shear_wave_has_backward_euler_decay() {
    // u = cos(pi (y+1/2)/N), v = 0 has zero normal stress. At the
    // two x ends supply the missing tangential traction explicitly
    // and leave the exterior x velocities at the analytic solution.
    let frequency = std::f32::consts::PI / N as f32;
    for mu in [0.00025, 0.002, 5.] {
        let mut g = Grid::new(mu);
        let decay = (1. + 4. * mu * (0.5 * frequency).sin().powi(2)).recip();
        let wave = |y| (frequency * (y as f32 + 0.5)).cos();
        for y in 0..N {
            for x in 0..=N {
                let f = &mut g.v[face(x, y, 4)];
                f[0] = wave(y) * if x == 0 || x == N { decay } else { 1. };
                f[3] = f32::from(x < N);
                if y > 0 {
                    let traction = mu * decay * (wave(y) - wave(y - 1));
                    if x == 0 {
                        f[1] = -traction;
                    }
                    if x == N - 1 {
                        f[1] = traction;
                    }
                }
            }
        }
        let out = g.run(if mu < 0.01 { 3 } else { 64 });
        for y in 0..N {
            for x in 0..=N {
                let f = out[face(x, y, 4)];
                assert!((f[0] - decay * wave(y)).abs() < 2e-5, "u({x},{y})={}", f[0]);
                assert!(f[1].abs() < 2e-5, "v({x},{y})={}", f[1]);
            }
        }
    }
}

#[test]
fn stiff_free_body_residual_and_momenta() {
    let mu = 100.;
    let mut g = Grid::new(mu);
    let step = [1, N + 1, (N + 1).pow(2)];
    for z in 0..N {
        for y in 0..N {
            for x in 0..N {
                let i = face(x, y, z);
                g.v[i][3] = 1.;
                for (a, offset) in step.iter().enumerate() {
                    for j in [i, i + offset] {
                        g.v[j][a] = ((j * 19 + a * 11) % 67) as f32 / 33. - 1.;
                    }
                }
            }
        }
    }
    // Independent, element-wise scatter of M(x-u) + D^T K D x.
    // Integrate the momentum error with the same dual half-cell
    // volumes, at the staggered positions (not the cell corners).
    for iterations in [1, 128] {
        let out = g.run(iterations);
        let mut r = vec![[0f64; 3]; F];
        let mut momentum = [0f64; 6];
        let mut norm = 0.;
        for z in 0..N {
            for y in 0..N {
                for x in 0..N {
                    let i = face(x, y, z);
                    let q = [x, y, z];
                    for a in 0..3 {
                        let b = (a + 1) % 3;
                        let c = (a + 2) % 3;
                        let j = i + step[a];
                        let normal =
                            2. * f64::from(mu) * (f64::from(out[j][a]) - f64::from(out[i][a]));
                        r[i][a] -= normal;
                        r[j][a] += normal;
                        for f in [i, j] {
                            let v = f64::from(g.v[f][a]);
                            let impulse = 0.5 * (f64::from(out[f][a]) - v);
                            r[f][a] += impulse;
                            norm += 0.5 * v * v;
                            momentum[a] += impulse;
                            momentum[3 + b] += (q[c] as f64 + 0.5) * impulse;
                            momentum[3 + c] -= (q[b] as f64 + 0.5) * impulse;
                        }
                        if q[a] > 0 && q[b] > 0 {
                            let shear = f64::from(mu)
                                * (f64::from(out[i][a]) - f64::from(out[i - step[b]][a])
                                    + f64::from(out[i][b])
                                    - f64::from(out[i - step[a]][b]));
                            r[i][a] += shear;
                            r[i][b] += shear;
                            r[i - step[b]][a] -= shear;
                            r[i - step[a]][b] -= shear;
                        }
                    }
                }
            }
        }
        let residual = (r.iter().flatten().map(|x| x * x).sum::<f64>() / norm).sqrt();
        eprintln!("stress {iterations}: residual {residual:.6}, momentum change {momentum:?}");
        // Compare impulse per unit mass (and per box length for
        // angular momentum), since the input velocity scale is one.
        let mass = (N * N * N) as f64;
        assert!(momentum[..3].iter().all(|x| x.abs() / mass < 1e-5));
        assert!(
            momentum[3..]
                .iter()
                .all(|x| x.abs() / (mass * N as f64) < 1e-5)
        );
        if iterations == 128 {
            assert!(residual < 0.002);
        }
    }
}

#[test]
fn bounded_phase_stress_matches_backward_euler() {
    let mut g = Grid::new(0.);
    g.sim.densities = [1.; 4];
    g.sim.viscosities = [0., 0.125, 0., 0.];
    g.sim.exponents = [0.357, 1., 1., 1.];
    g.sim.zero_mu[0] = 0.056;
    g.sim.inf_mu[0] = 0.0035;
    g.sim.seconds[0] = 3.31;
    g.tail = vec![[0; 4]; F];
    for (x, fraction) in [(1, 0.), (3, 0.5), (5, 1.)] {
        let i = face(x, 3, 4);
        g.v[i] = [-1., 0., 0., 1.];
        g.v[i + 1][0] = 1.;
        g.tail[i][1] = (262144. * fraction) as u32;
    }
    let out = g.run(31);
    // Symmetric normal strain: gamma^2 = 2 * (1 - (-1))^2.
    let blood = 0.0035 + (0.056 - 0.0035) * (1. + 8. * 3.31_f32.powi(2)).powf((0.357 - 1.) / 2.);
    for (x, mu) in [(1, blood), (3, 0.5 * (blood + 0.125)), (5, 0.125)] {
        let i = face(x, 3, 4);
        let expected = 1. / (1. + 8. * mu);
        assert!(
            (out[i][0] + expected).abs() < 1e-5,
            "phase {x}: {:?}",
            out[i]
        );
        assert!((out[i + 1][0] - expected).abs() < 1e-5);
    }
}
