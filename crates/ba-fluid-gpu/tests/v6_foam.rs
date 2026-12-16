//! Drive the packed secondary kernels on a known planar interface. No
//! dependence on random primary emission, pressure or the surface mesher.
use ba_fluid_gpu::{GpuSimParams, gpu_context::GpuContext, shaders};
use half::f16;
use wgpu::util::DeviceExt;

type Drop = [u32; 6];
const N: u32 = 9;
const DX: f32 = 0.01;
const DT: f32 = 1.0 / 120.0;

fn pair(x: f32, y: f32) -> u32 {
    u32::from(f16::from_f32(x).to_bits()) | (u32::from(f16::from_f32(y).to_bits()) << 16)
}

fn drop_at(p: [f32; 3], kind: u32, radius: f32, v: [f32; 3]) -> Drop {
    let [x, y, z] = p.map(|c| (c * 1048575. / N as f32).round() as u32);
    [
        x | kind << 27,
        y,
        z | (((radius / 0.002) * 4095.).round() as u32) << 20,
        pair(v[0], v[1]),
        pair(v[2], -1.),
        0,
    ]
}

fn velocity(w: Drop) -> [f32; 3] {
    [w[3], w[3] >> 16, w[4]].map(|v| f16::from_bits(v as u16).to_f32())
}

fn solve(input: &[Drop], layered: bool, clump: f32, v6: bool) -> Vec<Drop> {
    let ctx = GpuContext::acquire().unwrap();
    let device = &ctx.device;
    let count = input.len() as u32;
    let params = GpuSimParams {
        grid_dims: [N, N, N, 0],
        domain_min_dx: [0., 0., 0., DX],
        domain_max_inv_dx: [0., 0., 0., 1. / DX],
        fluid_phys: [1000., 0., 0.001, 0.072],
        gravity_dt: [0., 0., -9.81, DT],
        rheology: [0., 0., 0., 20.],
        whitewater_cfg: [0., 0., 0.45, count as f32],
        foam_b: [0., clump, 0.5, 2.],
        extra: [0.1, 0.00005, 0., 2.],
        witness_max: [0., 0., 0., 0.002],
        bounds_flags: [
            63 | (u32::from(v6) << 10),
            u32::from(clump > 0.) << 17,
            0,
            0,
        ],
        ..Default::default()
    };
    let grid: Vec<_> = (0..(N + 1).pow(3))
        .map(|i| {
            let z = i / (N + 1).pow(2);
            [0_f32, 0., 0., if layered { f32::from(z < 4) } else { 0.42 }]
        })
        .collect();
    let buf = |contents: &[u8], usage| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents,
            usage,
        })
    };
    let storage = wgpu::BufferUsages::STORAGE;
    let uniform = buf(bytemuck::bytes_of(&params), wgpu::BufferUsages::UNIFORM);
    let drops = buf(
        bytemuck::cast_slice(input),
        storage | wgpu::BufferUsages::COPY_SRC,
    );
    let mac = buf(bytemuck::cast_slice(&grid), storage);
    let bins = buf(&vec![0; 32 * grid.len()], storage);
    let even = buf(&vec![0; 16 * input.len()], storage);
    let odd = buf(&vec![0; 16 * input.len()], storage);
    let dl = buf(&vec![0; 4 * input.len()], storage);
    let module = ctx.create_shader(
        "foam test",
        &[
            shaders::WHITEWATER,
            "\n",
            include_str!("../shaders/cellular.wgsl"),
        ]
        .concat(),
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        let mut run = |name: &str, ids: &[u32], swap: bool, groups: u32| {
            let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                module: &module,
                layout: None,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            });
            let entries: Vec<_> = ids
                .iter()
                .map(|&binding| {
                    let b = match binding {
                        0 => &uniform,
                        1 => &drops,
                        2 => &mac,
                        5 => &bins,
                        6 | 7 => {
                            if (binding == 6) ^ swap {
                                &even
                            } else {
                                &odd
                            }
                        }
                        8 => &dl,
                        _ => unreachable!(),
                    };
                    wgpu::BindGroupEntry {
                        binding,
                        resource: b.as_entire_binding(),
                    }
                })
                .collect();
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(name),
                layout: &pipe.get_bind_group_layout(0),
                entries: &entries,
            });
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        };
        let groups = count.div_ceil(64);
        run("step_whitewater", &[0, 1, 2, 5], false, groups);
        if clump > 0. {
            run("clear_foam_bins", &[0, 5], false, N.pow(3).div_ceil(128));
            run("bin_foam", &[0, 1, 5, 7], true, groups);
            for k in 0..5 {
                run("foam_lambda", &[0, 1, 2, 5, 6, 8], k % 2 != 0, groups);
                run("foam_correct", &[0, 1, 2, 5, 6, 7, 8], k % 2 != 0, groups);
            }
            run("foam_finish", &[0, 1, 6], true, groups);
        }
    }
    ctx.queue.submit([encoder.finish()]);
    ctx.read_buffer_typed(&drops, input.len()).unwrap()
}

#[test]
fn tangent_clumping_volume_and_saturated_bin_replay() {
    let foam = |x, y, z| drop_at([x, y, z], 1, 0.0004, [0.; 3]);
    let mut drops = vec![foam(3.8, 4., 4.08), foam(4.2, 4., 4.08), foam(6., 6., 4.08)];
    // Dense bin spans multiple workgroups, including coincident sites.
    drops.extend((0..128).map(|i| {
        foam(
            1.1 + 0.04 * (i % 12) as f32,
            1.1 + 0.04 * (i % 9) as f32,
            4.08,
        )
    }));
    let result = solve(&drops, true, 1., true);
    assert_eq!(result, solve(&drops, true, 1., true));
    let [a, b, c] = [result[0], result[1], result[2]].map(velocity);
    assert!(
        a[0] > 0. && b[0] < 0.,
        "sparse foam should attract: {a:?}, {b:?}"
    );
    assert_eq!(c[0], 0., "self pressure must not move a singleton");
    assert!(
        result
            .iter()
            .copied()
            .map(velocity)
            .all(|v| v[2].abs() < 0.0001 && v.iter().all(|x| x.is_finite()))
    );
    let vertical = [foam(4., 4., 3.9), foam(4., 4., 4.3)];
    let thick = solve(&vertical, false, 1., true);
    assert!(velocity(thick[0])[2] > 0. && velocity(thick[1])[2] < 0.);
}

#[test]
fn surface_lock_buoyant_bubbles_and_burst_mist() {
    let drops = [
        drop_at([4., 4., 3.85], 1, 0.0005, [0.; 3]),
        drop_at([4., 4., 4.33], 1, 0.0005, [0.; 3]),
        drop_at([4., 4., 2.], 2, 0.0005, [0.; 3]),
        drop_at([4., 4., 4.1], 2, 0.0005, [0., 0., 1.]),
        drop_at([4., 4., 7.], 0, 0.00005, [2., 0., 0.]),
        drop_at([4., 4., 7.], 0, 0.001, [2., 0., 0.]),
    ];
    let result = solve(&drops, true, 0., true);
    let legacy = solve(&drops, true, 0., false);
    assert!(velocity(result[0])[2] > 0. && velocity(result[1])[2] < 0.);
    assert!(velocity(result[2])[2] > 0. && velocity(result[2])[2] < 0.5);
    assert_eq!((legacy[3][0] >> 27) & 3, 1);
    assert_eq!((result[3][0] >> 27) & 3, 0);
    assert_eq!(result[3][5], drops[3][5]);
    assert!(result[3][2] >> 20 < drops[3][2] >> 20);
    assert!(velocity(result[4])[0] < velocity(legacy[4])[0]);
    assert!(velocity(result[4])[0] < velocity(result[5])[0]);
}

#[test]
fn receding_surface_releases_foam_before_clumping_and_clears_fog() {
    // The old 1.3-cell look-below rule kept slow clusters hovering here.
    // Each point is over one cell above the planar interface, yet there
    // is liquid below it. Even a freshly surfacing bubble must fall.
    let mut drops = Vec::new();
    for (index, kind) in [1, 1, 2].into_iter().enumerate() {
        let mut w = drop_at([4.0 + index as f32 * 0.12, 4., 5.1], kind, 0.00045, [0.; 3]);
        w[0] |= (127 << 20) | (7 << 29);
        w[1] |= 7 << 29;
        drops.push(w);
    }
    let released = solve(&drops, true, 1., true);
    assert_eq!(released, solve(&drops, true, 0., true));
    for (w, original) in released.into_iter().zip(drops) {
        assert_eq!((w[0] >> 27) & 3, 0);
        assert_eq!(w[0] >> 20, 0, "carried foam density or film");
        assert_eq!(w[1] >> 29, 0);
        assert_eq!(
            w[2] >> 20,
            original[2] >> 20,
            "release must preserve drop volume"
        );
        assert_eq!(
            w[4] >> 16,
            original[4] >> 16,
            "spray is not short-lived mist"
        );
        let [x, y, z] = velocity(w);
        assert_eq!([x, y], [0.; 2]);
        assert!(
            (z + 9.81 * DT).abs() < 0.01,
            "expected gravity and drag; got {z}"
        );
    }
}

#[test]
fn wall_clamped_samples_cannot_anchor_a_floating_raft() {
    let drops = [
        drop_at([4., 0.15, 4.1], 1, 0.0004, [0.; 3]),
        drop_at([4., 1.5, 4.1], 1, 0.0004, [0.; 3]),
        drop_at([4., 0.15, 2.0], 2, 0.0004, [0.; 3]),
    ];
    let result = solve(&drops, true, 1., true);
    assert_eq!((result[0][0] >> 27) & 3, 0);
    assert_eq!((result[1][0] >> 27) & 3, 1);
    assert_eq!((result[2][0] >> 27) & 3, 2);
}

#[test]
fn buoyant_gas_and_returning_spray_feed_a_persistent_surface_film() {
    let drops = [
        drop_at([3., 4., 3.], 2, 0.00035, [0.; 3]),
        drop_at([3., 4., 3.82], 2, 0.00035, [0.; 3]),
        drop_at([5., 4., 4.3], 0, 0.00035, [0., 0., -1.]),
        drop_at([5., 4., 4.3], 0, 0.00035, [0., 0., 1.]),
        drop_at([5., 4., 4.08], 1, 0.00035, [0.; 3]),
    ];
    let after = solve(&drops, true, 1., true);
    assert_eq!(
        after.iter().map(|w| (w[0] >> 27) & 3).collect::<Vec<_>>(),
        [2, 1, 1, 0, 1]
    );
    assert!(velocity(after[0])[2] > 0.);
    assert!(velocity(after[1])[2] > 0.);
    assert!(velocity(after[2])[2] < 0.);
    assert!(velocity(after[3])[2] > 0.);
    for w in after {
        assert!(w[4] >> 16 > 0);
    }
}
