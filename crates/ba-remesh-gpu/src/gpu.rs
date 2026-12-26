use crate::{Mesh, Mode, Op, Settings, check_closed, scene::Scene};
use anyhow::{Context, Result, ensure};
use glam::{IVec3, Vec3};
use std::{collections::HashMap, sync::mpsc, time::Duration};
use wgpu::{BufferUsages as Usage, util::DeviceExt};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Cell {
    p: [f32; 3],
    flags: u32,
}

fn dispatch(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    scene: &Scene<'_>,
    s: Settings,
    op: u32,
) -> Result<Vec<(IVec3, Cell)>> {
    // Bound the amount of work submitted to the shared daemon device at
    // once. Complete and release each batch before allocating its successor.
    let mut cells = Vec::new();
    for bricks in scene.bricks.chunks(2048) {
        cells.extend(dispatch_batch(device, queue, scene, s, op, bricks)?);
    }
    Ok(cells)
}
fn dispatch_batch(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    scene: &Scene<'_>,
    s: Settings,
    op: u32,
    bricks: &[[i32; 4]],
) -> Result<Vec<(IVec3, Cell)>> {
    let limits = device.limits();
    let count = bricks.len() as u32;
    let width = count.min(limits.max_compute_workgroups_per_dimension);
    let mut capacity = u64::from(count) * 128;
    let data: [&[u8]; 3] = [
        bytemuck::cast_slice(&scene.nodes),
        scene.triangle_data(),
        bytemuck::cast_slice(bricks),
    ];
    let input = data.iter().map(|d| d.len() as u64).sum::<u64>();

    ensure!(
        limits.max_storage_buffers_per_shader_stage >= 4
            && limits.max_compute_workgroup_storage_size >= 729 * 20 + 272
            && limits.max_compute_invocations_per_workgroup >= 64
            && limits.max_compute_workgroup_size_x >= 64
            && width > 0
            && count.div_ceil(width) <= limits.max_compute_workgroups_per_dimension,
        "insufficient compute limits"
    );
    let limit = limits
        .max_buffer_size
        .min(limits.max_storage_buffer_binding_size);
    ensure!(
        data.iter().all(|d| d.len() as u64 <= limit),
        "GPU binding limit exceeded"
    );
    let radius = if op >= 4 {
        s.smooth_radius / s.voxel_size
    } else {
        0.
    };
    let params = [
        scene.split,
        scene.nodes.len() as u32,
        op,
        scene.caps[0],
        radius.to_bits(),
        u32::from(s.mode == Mode::DualContour),
        count,
        width,
        scene.caps[1],
        scene.caps[2],
        0,
        0,
    ];
    let init = |contents: &[u8], usage| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("remesh input"),
            contents,
            usage,
        })
    };
    loop {
        let size = (capacity + 1) * 16;
        ensure!(
            size <= limit && input + size * 2 + 48 <= s.budget_bytes,
            "GPU output exceeds memory budget or binding limit"
        );
        let alloc = |usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("remesh cells"),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let config = init(bytemuck::cast_slice(&params), Usage::UNIFORM);
        let [nodes, triangles, brick_buffer] = data.map(|d| init(d, Usage::STORAGE));
        let output = alloc(Usage::STORAGE | Usage::COPY_SRC);
        let staging = alloc(Usage::COPY_DST | Usage::MAP_READ);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("remesh.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("remesh.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("surface extraction"),
            layout: None,
            module: &shader,
            entry_point: Some("extract"),
            compilation_options: Default::default(),
            cache: None,
        });
        let buffers = [&config, &nodes, &triangles, &brick_buffer, &output];
        let entries: [_; 5] = std::array::from_fn(|i| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: buffers[i].as_entire_binding(),
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("remesh"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("remesh"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(width, count.div_ceil(width), 1);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &staging, 0, size);
        let submission = queue.submit([encoder.finish()]);
        let slice = staging.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        device.poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: Some(Duration::from_secs(120)),
        })?;
        rx.recv_timeout(Duration::from_secs(5))??;
        let mapped = slice.get_mapped_range()?;
        let used = u64::from(bytemuck::pod_read_unaligned::<u32>(&mapped[..4]));
        ensure!(used <= u64::from(count) * 512, "invalid GPU cell count");
        if used > capacity {
            capacity = used;
            continue;
        }
        // Workgroup reservation order is unspecified; restore lattice order.
        let mut packed =
            bytemuck::cast_slice::<_, Cell>(&mapped[16..16 + used as usize * 16]).to_vec();
        packed.sort_unstable_by_key(|c| c.flags);
        let mut active = Vec::with_capacity(packed.len());
        for cell in packed {
            let i = (cell.flags >> 7) as usize;
            let base = IVec3::from_slice(&bricks[i / 512]);
            let id = i as i32;
            let key = base + IVec3::new(id & 7, (id >> 3) & 7, (id >> 6) & 7);
            active.push((key, cell));
        }
        return Ok(active);
    }
}

fn stitch(scene: &Scene<'_>, active: &[(IVec3, Cell)]) -> Result<Mesh> {
    let mut mesh = Mesh::default();
    let mut ids = HashMap::with_capacity(active.len());
    for &(key, cell) in active {
        ids.insert(key, mesh.positions.len() as u32);
        mesh.positions
            .push((scene.origin + (key.as_vec3() + Vec3::from(cell.p)) * scene.pitch).to_array());
    }
    for (i, &(key, cell)) in active.iter().enumerate() {
        for k in 0..3 {
            if cell.flags & (1 << k) == 0 {
                continue;
            }
            // Own each crossing at its lower endpoint. Looking down the
            // positive axis the cycle has normal +axis for an inside start.
            let u = IVec3::AXES[(k + 1) % 3];
            let v = IVec3::AXES[(k + 2) % 3];
            let lookup = |p: IVec3| {
                ids.get(&p)
                    .copied()
                    .context("incomplete brick neighborhood")
            };
            let mut quad = [
                i as u32,
                lookup(key - u)?,
                lookup(key - u - v)?,
                lookup(key - v)?,
            ];
            if cell.flags & 8 == 0 {
                quad.swap(1, 3);
            }
            let [a, b, c, d] = quad.map(|id| Vec3::from(mesh.positions[id as usize]));
            let [da, db, dc, dd] =
                quad.map(|id| glam::DVec3::from(mesh.positions[id as usize].map(f64::from)));
            let min_ac = (db - da)
                .cross(dc - da)
                .length_squared()
                .min((dc - da).cross(dd - da).length_squared());
            let min_bd = (dc - db)
                .cross(dd - db)
                .length_squared()
                .min((dd - db).cross(da - db).length_squared());
            let flip = if min_ac == 0. && min_bd > 0. {
                true
            } else if min_bd == 0. && min_ac > 0. {
                false
            } else {
                a.distance_squared(c) > b.distance_squared(d)
            };
            if flip {
                quad.rotate_left(1);
            }
            let [a, b, c, d] = quad;
            mesh.triangles.extend([[a, b, c], [a, c, d]]);
            if scene.split as usize != scene.nodes.len() {
                // Until transfer, the material column holds the operand
                // that contributed this crossing, not the nearest shell.
                mesh.materials.extend([(cell.flags >> (4 + k)) & 1; 2]);
            }
        }
    }
    check_closed(&mesh)?;
    Ok(mesh)
}

// Ambiguous cells can have several disconnected sheets. If shifting the grid
// cannot separate them, use a conforming six-tetrahedron split of *every*
// active cell. Shared faces then use the same diagonal even across bricks.
// Reconstruct corner signs from GPU edge crossings and interpolate with the
// nearest source distances; this is an approximation in a smooth blend.
fn resolve_sheets(scene: &Scene<'_>, active: &[(IVec3, Cell)]) -> Result<Mesh> {
    let masks: HashMap<_, _> = active.iter().map(|(k, c)| (*k, c.flags & 15)).collect();
    let mut output = Mesh::default();
    let mut ids = HashMap::new();
    let mut distances = HashMap::new();
    for &(key, cell) in active {
        let mut inside = [false; 8];
        let mut points = [key; 8];
        inside[0] = cell.flags & 8 != 0;
        for i in 1usize..8 {
            let axis = i.trailing_zeros() as usize;
            let prev = i & (i - 1);
            points[i] = points[prev] + IVec3::AXES[axis];
            let crossing = masks
                .get(&points[prev])
                .is_some_and(|m| m & (1 << axis) != 0);
            inside[i] = inside[prev] ^ crossing;
        }
        for (a, b) in [(1, 3), (2, 3), (2, 6), (4, 6), (4, 5), (1, 5)] {
            let mut neg = [0; 4];
            let mut pos = [0; 4];
            let (mut n, mut m) = (0, 0);
            for v in [0, a, b, 7] {
                if inside[v] {
                    neg[n] = v;
                    n += 1;
                } else {
                    pos[m] = v;
                    m += 1;
                }
            }
            if n == 0 || m == 0 {
                continue;
            }
            let mut edge = |i: usize, j: usize| {
                let x = points[neg[i]];
                let y = points[pos[j]];
                *ids.entry((x, y)).or_insert_with(|| {
                    let mut distance = |p: IVec3| {
                        *distances
                            .entry(p)
                            .or_insert_with(|| scene.distance(p.as_vec3()).max(1e-5))
                    };
                    let dx = distance(x);
                    let dy = distance(y);
                    let t = (dx / (dx + dy)).clamp(0.01, 0.99);
                    let vertex = x.as_vec3().lerp(y.as_vec3(), t);
                    let index = output.positions.len() as u32;
                    output
                        .positions
                        .push((scene.origin + vertex * scene.pitch).to_array());
                    index
                })
            };
            let root = edge(0, 0);
            let (v, w, end) = match n {
                1 => (edge(0, 1), edge(0, 2), None),
                2 => (edge(0, 1), edge(1, 1), Some(edge(1, 0))),
                _ => (edge(1, 0), edge(2, 0), None),
            };
            let outward = (points[pos[0]] - points[neg[0]]).as_dvec3();
            let mut emit = |x: u32, y: u32| {
                let [p, q, r] =
                    [root, x, y].map(|id| Vec3::from(output.positions[id as usize]).as_dvec3());
                let forward = (q - p).cross(r - p).dot(outward) > 0.;
                output
                    .triangles
                    .push(if forward { [root, x, y] } else { [root, y, x] });
            };
            emit(v, w);
            if let Some(end) = end {
                emit(w, end);
            }
        }
    }
    check_closed(&output)?;
    Ok(output)
}
pub(crate) fn compute(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    a: &Mesh,
    b: Option<(&Mesh, Op)>,
    s: Settings,
    adaptivity: f64,
    preserve_sharp: bool,
) -> Result<Mesh> {
    let mut last = None;
    // A checkerboard face or a disconnected cell link is not representable
    // with one vertex per cell. Retry with a shifted lattice, never emit it.
    for (attempt, offset) in [
        Vec3::new(0.413, 0.521, 0.639),
        Vec3::new(0.721, 0.249, 0.346),
        Vec3::new(0.193, 0.823, 0.837),
    ]
    .into_iter()
    .enumerate()
    {
        let scene = Scene::new(a, b, s, offset)?;
        let cells = dispatch(device, queue, &scene, s, b.map_or(0, |v| v.1 as u32))?;
        if cells.is_empty()
            && matches!(
                b,
                Some((_, Op::Intersect | Op::Difference | Op::SmoothDifference))
            )
        {
            return Ok(Mesh::default());
        }
        ensure!(!cells.is_empty(), "no surface resolved at this voxel size");
        let mesh = stitch(&scene, &cells);
        let mesh = if attempt == 2 {
            mesh.or_else(|_| resolve_sheets(&scene, &cells))
        } else {
            mesh
        };
        match mesh {
            Ok(mut mesh) => {
                if adaptivity > 0. {
                    let pairs = (mesh.triangles.len() / 2) as f64;
                    let target_tris = 2 * ((pairs * (1. - adaptivity)).round() as usize).max(2);
                    mesh = crate::decimate_best_effort(
                        &mesh,
                        crate::Decimate {
                            target_tris,
                            preserve_uv_seams: false,
                            preserve_boundaries: true,
                            preserve_sharp,
                        },
                    )?;
                    check_closed(&mesh)?;
                }
                if s.transfer_attributes {
                    scene.transfer(&mut mesh);
                } else {
                    mesh.materials.clear();
                }
                return Ok(mesh);
            }
            Err(e) => last = Some(e),
        }
    }
    Err(last.unwrap()).context("ambiguous surface; reduce voxel size")
}
