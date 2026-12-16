//! Exercise the production rows and face gradient independently of Krylov convergence.
use ba_fluid_gpu::{GpuPressureParams, GpuSimParams, gpu_context::GpuContext, shaders};
use bytemuck::{bytes_of, cast_slice};
use wgpu::{Buffer, BufferUsages, util::DeviceExt as _};

const DIRICHLET: u32 = 1 << 31;
const CLEAR: [f32; 4] = [0., 0., 1., 10.];

fn buffer(ctx: &GpuContext, contents: &[u8]) -> Buffer {
    ctx.device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents,
            usage: BufferUsages::STORAGE
                | BufferUsages::UNIFORM
                | BufferUsages::COPY_SRC
                | BufferUsages::COPY_DST,
        })
}

fn dispatch(
    ctx: &GpuContext,
    shader: &wgpu::ShaderModule,
    entry: &str,
    bindings: &[(u32, &Buffer)],
    groups: u32,
) {
    let pipeline = ctx
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: None,
            module: shader,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        });
    let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(entry),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &bindings
            .iter()
            .map(|&(binding, buf)| wgpu::BindGroupEntry {
                binding,
                resource: buf.as_entire_binding(),
            })
            .collect::<Vec<_>>(),
    });
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(groups, 1, 1);
    }
    ctx.queue.submit([encoder.finish()]);
}

// One tile, dx=1/2, dt=1/4 and rho=2: unit velocity yields a stored RHS
// of 4, and a unit pressure difference changes velocity by 1/4 at theta=1.
struct Tile {
    params: GpuPressureParams,
    faces: Vec<[f32; 4]>,
    sdf: Vec<[f32; 4]>,
    pressure: Vec<f32>,
}

impl Tile {
    fn new(nx: u32, ny: u32, nz: u32) -> Self {
        let n = (nx * ny * nz) as usize;
        Self {
            params: GpuPressureParams {
                grid_dims: [nx, ny, nz, 0],
                domain_dx: [0.5, 2., 0.25, 2.],
                solver: [1., 0., 1., 0.],
                flags: [0, 2, 0, 1f32.to_bits()],
            },
            faces: vec![[0.; 4]; ((nx + 1) * (ny + 1) * (nz + 1)) as usize],
            sdf: vec![CLEAR; n],
            pressure: vec![0.; n],
        }
    }

    fn apply(&self, ctx: &GpuContext) -> (Vec<[u32; 4]>, Vec<[f32; 4]>) {
        let shader = ctx.create_shader("GFM", shaders::PRESSURE_SOLVE);
        let uniform = buffer(ctx, bytes_of(&self.params));
        let vel = buffer(ctx, cast_slice(&self.faces));
        let pressure = buffer(ctx, cast_slice(&self.pressure));
        let sdf = buffer(ctx, cast_slice(&self.sdf));
        let wall = buffer(ctx, cast_slice(&vec![[0f32; 4]; self.sdf.len()]));
        let frozen = buffer(ctx, cast_slice(&self.faces));
        let rows = buffer(ctx, cast_slice(&vec![[0u32; 4]; self.sdf.len()]));
        let tiles = buffer(ctx, &[0; 24]);
        let common = [
            (0, &uniform),
            (1, &vel),
            (2, &pressure),
            (4, &sdf),
            (5, &wall),
            (6, &frozen),
        ];
        let mut assembly = common.to_vec();
        assembly.extend([(7, &rows), (8, &tiles)]);
        dispatch(ctx, &shader, "assemble_tiles", &assembly, 1);
        // Supply an analytic pressure after assembly's warm-start preparation.
        ctx.queue
            .write_buffer(&pressure, 0, cast_slice(&self.pressure));
        dispatch(
            ctx,
            &shader,
            "subtract_pressure_gradient",
            &common,
            (self.faces.len() as u32).div_ceil(128),
        );
        (
            ctx.read_buffer_typed(&rows, self.sdf.len()).unwrap(),
            ctx.read_buffer_typed(&vel, self.faces.len()).unwrap(),
        )
    }
}

fn close(actual: f32, expected: f32) {
    assert!(
        (actual - expected).abs() <= 2e-5 * expected.abs().max(1.),
        "{actual} != {expected}"
    );
}

#[test]
fn flat_subcell_surface_outlet_and_density_source() {
    let ctx = GpuContext::acquire().unwrap();
    let mut t = Tile::new(7, 1, 1);
    t.params.flags[0] = 8; // +x open
    for (f, m) in t
        .faces
        .iter_mut()
        .zip([0.1875, 0.0625, 0.1255, 0., 1., 1.25, 1.])
    {
        f[3] = m;
    }
    t.faces[1][0] = 0.5;
    t.pressure[0] = -1.;
    t.pressure[2] = 0.04;
    let (s, v) = t.apply(&ctx);
    // Linear crossing halfway from cell 0. No curvature on a planar profile.
    assert_eq!(s[0][..2], [DIRICHLET, 0]);
    close(f32::from_bits(s[0][2]), 0.5);
    close(f32::from_bits(s[0][3]), 2.);
    close(v[1][0], 0.);
    assert_eq!(s[1], [0; 4]);
    // Both sides of cell 2 hit the theta=0.01 floor, with opposite normals.
    close(f32::from_bits(s[2][2]), 0.005);
    close(v[2][0], -1.);
    close(v[3][0], 1.);
    assert_eq!(s[5][..2], [255, 255]);
    assert!(f32::from_bits(s[5][3]) < 0.);
    assert_eq!(s[6][..2], [DIRICHLET | 255, 0]);
    close(f32::from_bits(s[6][2]), 0.5);
    t.params.flags[1] = 3;
    close(f32::from_bits(t.apply(&ctx).0[5][3]), 0.);
    t.params.flags[1] = 0;
    let (s, v) = t.apply(&ctx);
    assert_eq!(s[0][..2], [0, 255]); // Legacy ambient pressure at one dx.
    close(v[1][0], 0.25);
}

#[test]
fn cut_links_preserve_seals_and_apply_area_once() {
    let ctx = GpuContext::acquire().unwrap();
    let mut t = Tile::new(5, 1, 1);
    t.params.flags[3] = 0;
    // Tangent planes leave a 6/255 slit, projected at 7/255 in V6.
    t.sdf[0] = [-0.8, 0.6, 0., 0.057];
    t.sdf[2] = [-1., 0., 0., 0.1]; // sealed towards +x, despite two positive centers
    t.sdf[4] = [0.8, 0.6, 0., 0.057];
    t.faces[0][3] = 1.;
    t.faces[1][3] = 1.;
    t.faces[3][3] = 0.25;
    t.faces[4][0] = -0.5;
    t.pressure[3] = 1.;
    let (s, v) = t.apply(&ctx);
    assert_eq!(s[0][..2], [0, 7]);
    assert_eq!(s[1][0], DIRICHLET | 7);
    close(f32::from_bits(s[0][2]), 255. / 7.);
    assert_eq!(s[3][..2], [DIRICHLET, 0]);
    close(f32::from_bits(s[3][2]), 255. / 14.);
    close(v[3][0], 0.);
    close(f32::from_bits(s[3][3]), -14. / 255.);
    close(v[4][0], 0.);
}

#[test]
fn mixture_retains_air_occupancy_and_packed_density_weight() {
    let ctx = GpuContext::acquire().unwrap();
    let mut t = Tile::new(3, 1, 1);
    t.params.flags[3] = 0;
    t.params.solver[3] = 2.;
    for (f, (mass, rho)) in t.faces.iter_mut().zip([(1., 2.), (0.25, 6.), (0.125, 2.)]) {
        let m = half::f16::from_f32(mass).to_bits();
        let r = half::f16::from_f32(rho).to_bits();
        f[3] = f32::from_bits(u32::from(m) | (u32::from(r) << 16));
    }
    t.pressure[1] = 1.;
    let (s, v) = t.apply(&ctx);
    // The mixed threshold is 0.15, so theta=0.8. The edge to the left
    // has harmonic mobility 2/3, the air edge to the right (1/3)/0.8.
    assert_eq!(s[0][1], 682);
    assert_eq!(s[1][..2], [DIRICHLET | 682, 0]);
    close(f32::from_bits(s[1][2]), 12. / 13.);
    close(v[1][0], -1. / 6.);
    close(v[2][0], 5. / 48.);
}

#[test]
fn laplace_pressure_balances_sphere_and_is_absent_on_second_solve() {
    let ctx = GpuContext::acquire().unwrap();
    let mut t = Tile::new(8, 8, 8);
    // A quadratic color field has exact centered derivatives. At r=3 cells
    // the Laplace pressure is 2*sigma/(3*dx), below the curvature clamp.
    for z in 0..8 {
        for y in 0..8 {
            for x in 0..8 {
                let r2 = [x, y, z]
                    .map(|i| (i as f32 - 3.).powi(2))
                    .iter()
                    .sum::<f32>();
                t.faces[x + 9 * (y + 9 * z)][3] = (0.125 + (10. - r2) / 128.).max(0.);
            }
        }
    }
    t.pressure.fill(4. / 3.);
    let i = 6 + 8 * (3 + 8 * 3);
    let f = 7 + 9 * (3 + 9 * 3);
    let (s, v) = t.apply(&ctx);
    // One liquid neighbor, four tangential air neighbors at theta=1,
    // and one normal air neighbor at theta=1/7.
    close(f32::from_bits(s[i][2]), 1. / 12.);
    close(f32::from_bits(s[i][3]), -11. * 4. / 3.);
    close(v[f][0], 0.);
    t.params.flags[1] = 3;
    t.pressure.fill(0.);
    let (s, v) = t.apply(&ctx);
    close(f32::from_bits(s[i][2]), 1. / 12.);
    close(f32::from_bits(s[i][3]), 0.);
    close(v[f][0], 0.);
}

#[test]
fn v6_grid_forces_skip_explicit_tension() {
    let ctx = GpuContext::acquire().unwrap();
    let shader = ctx.create_shader("grid", shaders::LIQUID_GRID_UPDATE);
    let mut fixed = [[0i32; 8]; 16];
    fixed[1][6] = 262144; // isolated full cell
    fixed[2][1] = 262144; // valid x velocity at its right face
    let mass = buffer(&ctx, cast_slice(&fixed));
    let vel = buffer(&ctx, &[0; 256]);
    let previous = buffer(&ctx, &[0; 256]);
    let sdf = buffer(&ctx, cast_slice(&[CLEAR; 3]));
    let wall = buffer(&ctx, &[0; 48]);
    let rhs = buffer(&ctx, &[0; 256]);
    let run = |flags| {
        let params = GpuSimParams {
            grid_dims: [3, 1, 1, 0],
            domain_min_dx: [0., 0., 0., 0.5],
            gravity_dt: [0., 0., 0., 0.25],
            fluid_phys: [2., 0., 0., 1.],
            rheology: [1., 0., 0., 100.],
            bounds_flags: [flags, 0, 0, 0],
            ..Default::default()
        };
        let uniform = buffer(&ctx, bytes_of(&params));
        dispatch(
            &ctx,
            &shader,
            "grid_normalize_and_forces",
            &[
                (0, &uniform),
                (1, &mass),
                (2, &vel),
                (3, &previous),
                (4, &sdf),
                (5, &wall),
                (7, &rhs),
            ],
            1,
        );
        ctx.read_buffer_typed::<[f32; 4]>(&vel, 3).unwrap()[2][0]
    };
    assert!(run(0) < 0.);
    close(run(1 << 10), 0.);
}

#[test]
fn rayleigh_plateau_long_wave_grows_while_short_wave_relaxes() {
    use ba_fluid_gpu::{
        BoundaryMask, DomainConfig, GpuParticle, LiquidConfig, LiquidPreset,
        liquid_solver::GpuLiquidSolver,
    };
    let ctx = GpuContext::acquire().unwrap();
    let dx = 0.0005f32;
    let liquid = LiquidConfig {
        v6: true,
        max_particles: 50000,
        pressure_iters: 12,
        viscosity_iters: 3,
        flip_ratio: 0.82,
        enable_morton_sort: false,
        ..LiquidConfig::from_preset(LiquidPreset::Water)
    };
    let mut d = DomainConfig {
        resolution: [108, 16, 16],
        domain_min: [0.; 3],
        domain_max: [108. * dx, 16. * dx, 16. * dx],
        gravity: [0.; 3],
        fps: 1000.,
        min_substeps: 2,
        boundaries: BoundaryMask::all_closed(),
        liquid,
        ..Default::default()
    };
    d.meshing.enabled = false;
    d.liquid.whitewater.enabled = false;
    let mut solver = GpuLiquidSolver::new(ctx, d).unwrap();
    for period in [36., 18.] {
        solver.reset().unwrap();
        let k = std::f32::consts::TAU / period;
        let mut seed = Vec::new();
        // Equal-volume material discs, then an 8% radial perturbation.
        // Multiply volumes by the Jacobian to keep density uniform.
        for i in 0..216 {
            let x = (i as f32 + 0.5) / 2.;
            let f = 1. + 0.08 * (x * k).cos();
            let vol = (dx * 0.5).powi(3) * f * f;
            for j in -8..8 {
                for l in -8..8 {
                    let y = (j as f32 + 0.5) * 0.5;
                    let z = (l as f32 + 0.5) * 0.5;
                    if y * y + z * z > 16. {
                        continue;
                    }
                    seed.push(GpuParticle {
                        pos_mass: [x * dx, (8. + y * f) * dx, (8. + z * f) * dx, 1000. * vol],
                        vel_vol: [0., 0., 0., vol],
                        c2_flags: [0., 0., 0., f32::from_bits(1)],
                        ..Default::default()
                    });
                }
            }
        }
        // First axial Fourier coefficient of material volume. Measure the
        // central 36 cells, separated from both end caps by one wavelength.
        let amplitude = |particles: &[GpuParticle]| {
            let mut signal = 0.;
            let mut weight = 0.;
            for p in particles {
                let x = p.pos_mass[0] / dx;
                if (36.0..=72.0).contains(&x) {
                    signal += p.vel_vol[3] * (x * k).cos();
                    weight += p.vel_vol[3];
                }
            }
            signal / weight
        };
        let before = amplitude(&seed);
        solver.append_particles(&seed).unwrap();
        // t = 3.04 sqrt(rho R^3/sigma), R = 4 dx.
        for frame in 0..32 {
            solver.step_frame(frame, frame as f32 / 1000., &[]).unwrap();
        }
        let after = amplitude(&solver.read_particles().unwrap());
        eprintln!("kR={} amplitude {before} -> {after}", k * 4.);
        if k * 4. < 1. {
            assert!(after > 1.25 * before);
        } else {
            assert!(after.abs() < 0.85 * before);
        }
    }
}
