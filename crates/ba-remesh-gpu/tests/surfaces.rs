use ba_remesh_gpu::*;
use glam::DVec3;

fn gpu() -> (wgpu::Device, wgpu::Queue) {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = if cfg!(target_os = "macos") {
        wgpu::Backends::METAL
    } else if cfg!(windows) {
        wgpu::Backends::DX12
    } else {
        wgpu::Backends::VULKAN
    };
    #[cfg(windows)]
    if let Some(compiler) = wgpu::Dx12Compiler::from_env() {
        desc.backend_options.dx12.shader_compiler = compiler;
    }
    let instance = wgpu::Instance::new(desc);
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .unwrap();
    let info = adapter.get_info();
    eprintln!("{} {:?}", info.name, info.backend);
    assert_ne!(info.device_type, wgpu::DeviceType::Cpu);
    pollster::block_on(adapter.request_device(&Default::default())).unwrap()
}
fn cube(x: f32, material: u32) -> Mesh {
    let mut positions = Vec::new();
    for i in 0..8 {
        positions.push([
            x + (i & 1) as f32,
            ((i >> 1) & 1) as f32,
            ((i >> 2) & 1) as f32,
        ]);
    }
    Mesh {
        positions,
        triangles: vec![
            [0, 2, 3],
            [0, 3, 1],
            [4, 5, 7],
            [4, 7, 6],
            [0, 1, 5],
            [0, 5, 4],
            [2, 6, 7],
            [2, 7, 3],
            [0, 4, 6],
            [0, 6, 2],
            [1, 3, 7],
            [1, 7, 5],
        ],
        materials: vec![material; 12],
        uvs: vec![[[0., 0.], [1., 0.], [0., 1.]]; 12],
    }
}
fn volume(m: &Mesh) -> f64 {
    check_closed(m).unwrap();
    m.triangles
        .iter()
        .map(|f| {
            let [a, b, c] = f.map(|i| DVec3::from(m.positions[i as usize].map(f64::from)));
            a.dot(b.cross(c)) / 6.
        })
        .sum()
}
#[test]
#[ignore = "requires a hardware compute adapter"]
fn surfaces() -> anyhow::Result<()> {
    let (d, q) = gpu();
    let a = cube(0., 2);
    let b = cube(0.5, 3);
    let s = Settings {
        voxel_size: 1. / 32.,
        smooth_radius: 0.125,
        ..Default::default()
    };
    assert!(
        remesh(
            &d,
            &q,
            &a,
            Settings {
                budget_bytes: 1,
                ..s
            }
        )
        .is_err()
    );
    for mode in [Mode::DualContour, Mode::SurfaceNets] {
        let m = remesh(&d, &q, &a, Settings { mode, ..s })?;
        let v = volume(&m);
        let error = m
            .positions
            .iter()
            .map(|p| {
                p.iter()
                    .map(|&x| x.abs().min((1. - x).abs()))
                    .fold(f32::INFINITY, f32::min)
            })
            .sum::<f32>()
            / m.positions.len() as f32;
        eprintln!(
            "{mode:?}: {} triangles, V={v}, mean distance={error} voxels",
            m.triangles.len(),
            error = error / s.voxel_size
        );
        assert!((v - 1.).abs() < 0.02 && error < 0.5 * s.voxel_size);
        assert_eq!(m.materials, vec![2; m.triangles.len()]);
        assert_eq!(m.uvs.len(), m.triangles.len());
        assert_eq!(m, remesh(&d, &q, &a, Settings { mode, ..s })?);
        if mode == Mode::DualContour {
            assert_eq!(m, boolean(&d, &q, &a, &a, Op::Union, s)?);
        }
    }
    for (op, target) in [
        (Op::Union, 1.5),
        (Op::Intersect, 0.5),
        (Op::Difference, 0.5),
        (Op::SmoothUnion, 1.5),
        (Op::SmoothDifference, 0.5),
    ] {
        let m = boolean(&d, &q, &a, &b, op, s)?;
        let v = volume(&m);
        eprintln!("{op:?}: {} triangles, V={v}", m.triangles.len());
        if matches!(op, Op::Union | Op::Intersect | Op::Difference) {
            assert!((v - target).abs() < 0.02 * target);
        }
        if matches!(op, Op::Union | Op::Intersect) {
            let reverse = boolean(&d, &q, &b, &a, op, s)?;
            assert_eq!(m.positions, reverse.positions);
            assert_eq!(m.triangles, reverse.triangles);
        }
        if op == Op::Union {
            assert!(m.materials.contains(&2) && m.materials.contains(&3));
        }
    }
    assert!(
        boolean(&d, &q, &a, &a, Op::Difference, s)?
            .triangles
            .is_empty()
    );
    let mut inner = cube(0., 9);
    for p in &mut inner.positions {
        for c in p {
            *c = 0.003 + *c * 0.994;
        }
    }
    let union = boolean(&d, &q, &a, &inner, Op::Union, s)?;
    assert!(
        union.materials.iter().all(|m| *m == 2),
        "buried material leaked"
    );
    let coarse = Settings {
        voxel_size: 0.25,
        ..s
    };
    let adaptive = remesh_adaptive(&d, &q, &a, coarse, 0.9, true)?;
    check_closed(&adaptive)?;
    let mut sheet = a.clone();
    sheet.triangles.truncate(2);
    sheet.uvs.truncate(2);
    sheet.materials.truncate(2);
    assert!(remesh(&d, &q, &sheet, s).is_err());
    let mut crack = a.clone();
    let mut p = crack.positions[0];
    p[2] += 0.0001;
    crack.positions.push(p);
    crack.triangles[0][0] = 8;
    assert!((volume(&remesh(&d, &q, &crack, s)?) - 1.).abs() < 0.02);
    Ok(())
}
