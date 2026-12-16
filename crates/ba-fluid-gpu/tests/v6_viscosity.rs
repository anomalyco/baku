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

    fn run(&self, sweeps: u32) -> Vec<[f32; 4]> {
        let ctx = GpuContext::acquire().unwrap();
        let shader = ctx.create_shader(
            "viscous",
            concat!(
                include_str!("../shaders/aperture.wgsl"),
                include_str!("../shaders/viscous.wgsl")
            ),
        );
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
        let buffers = [
            make(bytes_of(&self.sim)),
            make(cast_slice(&self.v)),
            make(cast_slice(&source)),
            make(cast_slice(&fixed)),
            make(cast_slice(&self.sdf)),
            make(cast_slice(&self.wall)),
        ];
        let build = |entry, scratch: bool, count| {
            let pipeline = ctx
                .device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: None,
                    layout: None,
                    module: &shader,
                    entry_point: Some(entry),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &[("READ_SCRATCH", f64::from(scratch))],
                        ..Default::default()
                    },
                    cache: None,
                });
            let bind = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &buffers[..count]
                    .iter()
                    .enumerate()
                    .map(|(i, b)| wgpu::BindGroupEntry {
                        binding: i as u32,
                        resource: b.as_entire_binding(),
                    })
                    .collect::<Vec<_>>(),
            });
            (pipeline, bind)
        };
        let freeze = build("freeze", false, 5);
        let sweep = [build("jacobi", false, 6), build("jacobi", true, 6)];
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            for (pipeline, bind) in
                std::iter::once(&freeze).chain((1..=sweeps).rev().map(|i| &sweep[(i & 1) as usize]))
            {
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, bind, &[]);
                pass.dispatch_workgroups(1, N as u32 + 1, N as u32 + 1);
            }
        }
        ctx.queue.submit([encoder.finish()]);
        if !self.tail.is_empty() {
            let after = ctx
                .read_buffer_typed::<[u32; 4]>(&buffers[3], 3 * F)
                .unwrap();
            assert_eq!(&after[2 * F..], &self.tail);
        }
        let frozen = ctx.read_buffer_typed::<[f32; 4]>(&buffers[2], F).unwrap();
        for (i, f) in frozen.iter().enumerate() {
            assert_eq!(&f[..3], &self.v[i][..3]);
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
