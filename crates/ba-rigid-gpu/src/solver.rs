use crate::{Body, Pose, Quat, Settings, Shape, Vec3, pack};
use anyhow::{Result, ensure};
use bytemuck::{Pod, Zeroable};
use std::{
    sync::mpsc,
    time::Instant,
};
use wgpu::{BufferUsages as Usage, util::DeviceExt};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    gravity: [f32; 4],
    counts: [u32; 4],
    tuning: [f32; 4],
}

const STRIDE: u64 = 256;
const CONTACT_BYTES: u64 = 64;
const MAX_CONTACTS: u64 = 96;
const MAX_HISTORY: u64 = 64 << 20;

struct Plan {
    n: u32,
    cells: u32,
    frame_bytes: u64,
    batch: u32,
    sizes: [u64; 9],
    total: u64,
}

fn plan(bodies: &[Body], s: Settings, contact_limit: u64) -> Result<Plan> {
    ensure!(!bodies.is_empty(), "expected at least one rigid body");
    ensure!(
        u32::try_from(bodies.len()).is_ok(),
        "rigid body count exceeds u32 range"
    );
    ensure!(
        s.frames >= 1 && s.substeps >= 1 && s.iterations >= 1,
        "invalid rigid frame or iteration count"
    );
    ensure!(
        s.gravity.is_finite() && (0.01..=100000.).contains(&s.fps),
        "invalid gravity or fps"
    );
    let overflow = |what: &str| anyhow::anyhow!("rigid {what} size overflow");
    let n = bodies.len() as u64;
    let cells = (2 * n)
        .checked_next_power_of_two()
        .ok_or_else(|| overflow("grid"))?;
    ensure!(
        u32::try_from(cells).is_ok() && cells + 3 * n < u64::from(u32::MAX),
        "rigid grid exceeds u32 range"
    );
    let frame_bytes = n.checked_mul(32).ok_or_else(|| overflow("frame"))?;
    let steps = u64::from(s.frames)
        .checked_mul(u64::from(s.substeps))
        .ok_or_else(|| overflow("substep"))?;
    let uniform_bytes = STRIDE
        .checked_mul(steps)
        .ok_or_else(|| overflow("uniform"))?;
    ensure!(
        uniform_bytes <= u64::from(u32::MAX),
        "rigid uniform timeline exceeds u32 offset range"
    );
    // Bound command-buffer growth as well as output bytes. A single
    // submission never spans more than 256 substeps or 8192 dispatches.
    let per_frame = u64::from(s.substeps)
        .checked_mul(
            u64::from(s.iterations)
                .checked_add(3)
                .ok_or_else(|| overflow("iteration"))?,
        )
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| overflow("dispatch"))?;
    let batch = (MAX_HISTORY / frame_bytes)
        .min(u64::from(s.frames))
        .min((256 / u64::from(s.substeps)).max(1))
        .min((8192 / per_frame).max(1))
        .max(1);
    let mut tris = 0u64;
    let mut keys = 0u64;
    for body in bodies {
        if let Shape::Hull { faces, .. } | Shape::Mesh { faces, .. } = &body.shape {
            tris = tris
                .checked_add(faces.len() as u64)
                .ok_or_else(|| overflow("triangle"))?;
        }
        keys = keys
            .checked_add(body.keyframes.len() as u64)
            .ok_or_else(|| overflow("keyframe"))?;
    }
    // Grid reserves at most N oversized entries. History and its host-visible
    // staging buffer are simultaneously resident; account for both, and the
    // retained CPU result as well to bound host allocations for long bakes.
    let contact_capacity = (contact_limit / CONTACT_BYTES / n).clamp(1, MAX_CONTACTS);
    let sizes = [
        uniform_bytes,
        n.checked_mul(64).ok_or_else(|| overflow("state"))?,
        n.checked_mul(64).ok_or_else(|| overflow("state"))?,
        n.checked_mul(96).ok_or_else(|| overflow("info"))?,
        tris.max(1)
            .checked_mul(48)
            .ok_or_else(|| overflow("triangle"))?,
        (cells + 3 * n + 1)
            .checked_mul(4)
            .ok_or_else(|| overflow("grid"))?,
        n.checked_mul(CONTACT_BYTES)
            .and_then(|v| v.checked_mul(contact_capacity))
            .ok_or_else(|| overflow("contact"))?,
        keys.checked_mul(32)
            .ok_or_else(|| overflow("keyframe"))?
            .max(16),
        frame_bytes
            .checked_mul(batch)
            .ok_or_else(|| overflow("history"))?,
    ];
    let mut total = 0u64;
    for &size in &sizes {
        total = total.checked_add(size).ok_or_else(|| overflow("total"))?;
    }
    let retained = frame_bytes
        .checked_mul(u64::from(s.frames))
        .ok_or_else(|| overflow("total"))?;
    total = total
        .checked_add(sizes[8])
        .and_then(|v| v.checked_add(104))
        .and_then(|v| v.checked_add(retained))
        .ok_or_else(|| overflow("total"))?;
    ensure!(
        total <= s.budget_bytes,
        "rigid bake needs {total} bytes; budget is {}",
        s.budget_bytes
    );
    Ok(Plan {
        n: n as u32,
        cells: cells as u32,
        frame_bytes,
        batch: batch as u32,
        sizes,
        total,
    })
}

/// Conservative working set, including staging and retained transforms.
pub fn estimate_bytes(bodies: &[Body], settings: Settings) -> Result<u64> {
    Ok(plan(bodies, settings, settings.budget_bytes.max(1))?.total)
}

// Compile only reachable shape pairs. In particular, FXC expands every
// reachable narrowphase into the gather loop, even for a pile of boxes.
fn shader(info: &[pack::Info]) -> String {
    let mut total = [0usize; 5];
    for body in info {
        total[body.geo[0] as usize] += 1;
    }
    let mut source = [include_str!("layout.wgsl"), include_str!("primitives.wgsl")].join("\n");
    if total[3] + total[4] > 0 {
        source.push_str(include_str!("poly.wgsl"));
    }
    source.push_str("\nfn collide(a:State,b:State,ia:Info,ib:Info)->Contact {\n");
    for (left, right, call) in [
        (0, 0, "prim_sphereSphere(a,ia,b,ib)"),
        (0, 1, "prim_sphereBox(a,ia,b,ib)"),
        (0, 2, "prim_sphereCapsule(a,ia,b,ib)"),
        (0, 3, "polyFlip(polyHullSphere(b,ib,a,ia))"),
        (0, 4, "polySphereMesh(a,ia,b,ib)"),
        (1, 1, "prim_boxBox(a,ia,b,ib)"),
        (1, 2, "prim_boxCapsule(a,ia,b,ib)"),
        (1, 3, "polyConvexConvex(a,ia,b,ib)"),
        (1, 4, "polyConvexMesh(a,ia,b,ib)"),
        (2, 2, "prim_capsuleCapsule(a,ia,b,ib)"),
        (2, 3, "polyFlip(polyHullCapsule(b,ib,a,ia))"),
        (2, 4, "polyCapsuleMesh(a,ia,b,ib)"),
        (3, 3, "polyConvexConvex(a,ia,b,ib)"),
        (3, 4, "polyConvexMesh(a,ia,b,ib)"),
    ] {
        if total[left] > 0 && total[right] > usize::from(left == right) {
            source.push_str(&format!(
                "if ia.geo.x=={left}u && ib.geo.x=={right}u {{return {call};}}\n"
            ));
        }
    }
    source.push_str("return miss();\n}\n");
    source.push_str(include_str!("solve.wgsl"));
    source
}

/// Bake on a hardware device. Frame zero is the supplied initial state. Rows
/// preserve input body order and include static and animated colliders.
pub fn solve(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    bodies: &[Body],
    s: Settings,
) -> Result<Vec<Vec<Pose>>> {
    let began = Instant::now();
    let profile = std::env::var_os("BA_RIGID_TIMINGS").is_some();
    let limits = device.limits();
    let contact_limit = limits
        .max_storage_buffer_binding_size
        .min(s.budget_bytes.max(1));
    let p = plan(bodies, s, contact_limit)?;
    ensure!(
        limits.max_storage_buffers_per_shader_stage >= 8
            && limits.min_uniform_buffer_offset_alignment <= STRIDE as u32,
        "insufficient compute binding limits"
    );
    ensure!(
        p.sizes[0] <= u64::from(u32::MAX)
            && p.n.div_ceil(64) <= limits.max_compute_workgroups_per_dimension
            && p.cells.div_ceil(64) <= limits.max_compute_workgroups_per_dimension,
        "rigid timeline or dispatch exceeds adapter limits"
    );
    ensure!(
        p.sizes.iter().all(|&size| size <= limits.max_buffer_size)
            && p.sizes[8] + 56 <= limits.max_buffer_size
            && p.sizes[1..]
                .iter()
                .all(|&size| size <= limits.max_storage_buffer_binding_size),
        "rigid buffer exceeds device binding limit"
    );
    let mut data = pack::pack(bodies, s)?;
    let mut radii = data.radii.clone();
    radii.sort_unstable_by(f32::total_cmp);
    // Keep mixed-size shards in the grid. Outliers such as a floor slab
    // must not inflate each cell to scene size or occupy thousands of cells.
    let cutoff = radii[(radii.len() - 1) / 2] * 3.0;
    let cell = 2.0 * radii[radii.partition_point(|r| *r <= cutoff) - 1];
    ensure!(
        cell.is_finite() && cell > 0.0 && cell.recip().is_finite(),
        "invalid rigid cell size"
    );
    let large: Vec<u32> = data
        .radii
        .iter()
        .enumerate()
        .filter(|(i, r)| {
            2.0 * **r > cell
                || (bodies[*i].mass == 0.0
                    && matches!(bodies[*i].shape, Shape::Box { .. } | Shape::Mesh { .. }))
        })
        .map(|(i, _)| i as u32)
        .collect();
    let mut grid = vec![0u32; (p.cells + 2 * p.n + large.len() as u32 + 1) as usize];
    let base = (p.cells + p.n) as usize;
    grid[base..base + large.len()].copy_from_slice(&large);
    let mut uniforms = vec![0u8; p.sizes[0] as usize];
    for (step, slot) in uniforms
        .as_chunks_mut::<{ STRIDE as usize }>()
        .0
        .iter_mut()
        .enumerate()
    {
        let frame = step as u32 / s.substeps + 1;
        let cfg = Params {
            gravity: s
                .gravity
                .extend(1.0 / (s.fps * s.substeps as f32))
                .to_array(),
            counts: [p.n, p.cells, s.substeps, large.len() as u32],
            tuning: [cell, cell.recip(), step as f32, (frame % p.batch) as f32],
        };
        slot[..size_of::<Params>()].copy_from_slice(bytemuck::bytes_of(&cfg));
    }
    // record() for the first frame uses a dedicated final uniform slot.
    let initial = (s.frames - 1) * s.substeps;
    let offset = initial as usize * STRIDE as usize;
    uniforms[offset + 44..offset + 48].fill(0);
    let init = |label, contents: &[u8], usage| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents,
            usage,
        })
    };
    let empty = |label, size, usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let uniform = init("rigid steps", &uniforms, Usage::UNIFORM);
    if data.triangles.is_empty() {
        data.triangles.push([[0.; 4]; 3]);
    }
    if data.keys.is_empty() {
        data.keys.push([0.; 4]);
    }
    let states = [
        init(
            "rigid initial",
            bytemuck::cast_slice(&data.states),
            Usage::STORAGE,
        ),
        empty("rigid scratch", p.sizes[2], Usage::STORAGE),
    ];
    let info = init(
        "rigid material",
        bytemuck::cast_slice(&data.info),
        Usage::STORAGE,
    );
    let triangles = init(
        "rigid triangles",
        bytemuck::cast_slice(&data.triangles),
        Usage::STORAGE,
    );
    let cells = init(
        "rigid grid",
        bytemuck::cast_slice(&grid),
        Usage::STORAGE | Usage::COPY_SRC,
    );
    let contacts = empty("rigid constraints", p.sizes[6], Usage::STORAGE);
    let keys = init(
        "rigid animation",
        bytemuck::cast_slice(&data.keys),
        Usage::STORAGE,
    );
    let history = empty(
        "rigid history",
        p.sizes[8],
        Usage::STORAGE | Usage::COPY_SRC,
    );
    let staging = empty(
        "rigid readback",
        p.sizes[8] + 56,
        Usage::COPY_DST | Usage::MAP_READ,
    );
    let entries: [_; 9] = std::array::from_fn(|i| wgpu::BindGroupLayoutEntry {
        binding: i as u32,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: if i == 0 {
                wgpu::BufferBindingType::Uniform
            } else {
                wgpu::BufferBindingType::Storage {
                    read_only: matches!(i, 1 | 3 | 4 | 7),
                }
            },
            has_dynamic_offset: i == 0,
            min_binding_size: None,
        },
        count: None,
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("rigid"),
        entries: &entries,
    });
    let groups = [0, 1].map(|i| {
        let buffers = [
            &uniform,
            &states[i],
            &states[1 - i],
            &info,
            &triangles,
            &cells,
            &contacts,
            &keys,
            &history,
        ];
        let entries: [_; 9] = std::array::from_fn(|k| wgpu::BindGroupEntry {
            binding: k as u32,
            resource: if k == 0 {
                wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &uniform,
                    offset: 0,
                    size: wgpu::BufferSize::new(size_of::<Params>() as u64),
                })
            } else {
                buffers[k].as_entire_binding()
            },
        });
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rigid"),
            layout: &layout,
            entries: &entries,
        })
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("rigid"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("rigid.wgsl"),
        source: wgpu::ShaderSource::Wgsl(shader(&data.info).into()),
    });
    let [clear, predict, gather, project, record] =
        ["clear", "predict", "gather", "project", "record"].map(|name| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        });
    let timers = (profile
        && device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES))
    .then(|| {
        let queries = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("rigid dispatch timing"),
            ty: wgpu::QueryType::Timestamp,
            count: 6,
        });
        let resolve = empty(
            "rigid timestamps",
            48,
            Usage::QUERY_RESOLVE | Usage::COPY_SRC,
        );
        (queries, resolve)
    });
    if profile {
        eprintln!("rigid prepare (including pipelines): {:?}", began.elapsed());
    }
    let mut result = Vec::with_capacity(s.frames as usize);
    let mut current = 0usize;
    let threads = p.n.div_ceil(64);
    for start in (0..s.frames).step_by(p.batch as usize) {
        let end = (start + p.batch).min(s.frames);
        let bytes = (end - start) as u64 * p.frame_bytes;
        let encoding = Instant::now();
        let sample = timers.as_ref().filter(|_| end > 1);
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rigid bake"),
                timestamp_writes: None,
            });
            for frame in start..end {
                let mut step = initial;
                if frame > 0 {
                    for substep in 0..s.substeps {
                        step = (frame - 1) * s.substeps + substep;
                        let offsets = [step * STRIDE as u32];
                        pass.set_bind_group(0, &groups[current], &offsets);
                        let timestamp = |pass: &mut wgpu::ComputePass<'_>, k| {
                            if frame == end - 1
                                && substep == s.substeps - 1
                                && let Some((query, _)) = sample
                            {
                                pass.write_timestamp(query, k);
                            }
                        };
                        timestamp(&mut pass, 0);
                        pass.set_pipeline(&clear);
                        pass.dispatch_workgroups(p.cells.div_ceil(64), 1, 1);
                        timestamp(&mut pass, 1);
                        pass.set_pipeline(&predict);
                        pass.dispatch_workgroups(threads, 1, 1);
                        current = 1 - current;
                        pass.set_bind_group(0, &groups[current], &offsets);
                        timestamp(&mut pass, 2);
                        pass.set_pipeline(&gather);
                        pass.dispatch_workgroups(threads, 1, 1);
                        timestamp(&mut pass, 3);
                        pass.set_pipeline(&project);
                        for _ in 0..s.iterations {
                            pass.set_bind_group(0, &groups[current], &offsets);
                            pass.dispatch_workgroups(threads, 1, 1);
                            current = 1 - current;
                        }
                        timestamp(&mut pass, 4);
                    }
                }
                pass.set_bind_group(0, &groups[current], &[step * STRIDE as u32]);
                pass.set_pipeline(&record);
                pass.dispatch_workgroups(threads, 1, 1);
            }
            if let Some((query, _)) = sample {
                pass.write_timestamp(query, 5);
            }
        }
        if let Some((query, resolve)) = sample {
            encoder.resolve_query_set(query, 0..6, resolve, 0);
            encoder.copy_buffer_to_buffer(resolve, 0, &staging, bytes + 8, 48);
        }
        encoder.copy_buffer_to_buffer(&history, 0, &staging, 0, bytes);
        encoder.copy_buffer_to_buffer(&cells, cells.size() - 4, &staging, bytes, 4);
        let submission = queue.submit([encoder.finish()]);
        let submitted = Instant::now();
        let slice = staging.slice(..bytes + if sample.is_some() { 56 } else { 8 });
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        device.poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: None,
        })?;
        rx.recv()??;
        let mapped = slice.get_mapped_range()?;
        let decoding = Instant::now();
        if sample.is_some() {
            let ticks: &[u64] = bytemuck::cast_slice(&mapped[bytes as usize + 8..]);
            let us: Vec<_> = ticks
                .windows(2)
                .map(|w| {
                    w[1].wrapping_sub(w[0]) as f64 * queue.get_timestamp_period() as f64 / 1000.
                })
                .collect();
            eprintln!(
                "rigid last substep µs [clear, predict, gather, project total, record]: {us:?}"
            );
        }
        let status =
            bytemuck::pod_read_unaligned::<u32>(&mapped[bytes as usize..bytes as usize + 4]);
        ensure!(
            status & 1 == 0,
            "rigid contact limit exceeded ({} per body)",
            p.sizes[6] / CONTACT_BYTES / u64::from(p.n)
        );
        ensure!(status & 2 == 0, "invalid rigid state during solve");
        let poses: &[[[f32; 4]; 2]] = bytemuck::cast_slice(&mapped[..bytes as usize]);
        for frame in poses.chunks_exact(p.n as usize) {
            let mut row = Vec::with_capacity(frame.len());
            for [pos, q] in frame {
                let position = Vec3::from_slice(pos);
                let rotation = Quat::from_array(*q);
                ensure!(
                    position.is_finite() && rotation.is_normalized(),
                    "nonfinite rigid transform"
                );
                row.push(Pose { position, rotation });
            }
            result.push(row);
        }
        drop(mapped);
        staging.unmap();
        if profile {
            eprintln!(
                "rigid {start}..{end} encode+submit {:?}, wait+map {:?}, decode {:?}",
                submitted - encoding,
                decoding - submitted,
                decoding.elapsed()
            );
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ball() -> Body {
        Body::new(Shape::Sphere { radius: 0.25 }, Vec3::ZERO, 1.0)
    }

    #[test]
    fn estimate_accepts_long_high_rate_bakes() {
        let bodies = [ball()];
        let settings = Settings {
            frames: 30_000,
            substeps: 128,
            iterations: 256,
            budget_bytes: 4 << 30,
            ..Settings::default()
        };
        let bytes = estimate_bytes(&bodies, settings).unwrap();
        assert!(bytes > 0);
        let over = Settings {
            budget_bytes: bytes - 1,
            ..settings
        };
        assert!(estimate_bytes(&bodies, over).is_err());
    }

    #[test]
    fn substeps_beyond_old_batch_divisor_still_batch() {
        let bodies = [ball()];
        let settings = Settings {
            frames: 30,
            substeps: 512,
            iterations: 256,
            budget_bytes: 4 << 30,
            ..Settings::default()
        };
        let p = plan(&bodies, settings, MAX_CONTACTS * CONTACT_BYTES).unwrap();
        assert!(p.batch >= 1);
        assert!(estimate_bytes(&bodies, settings).is_ok());
    }

    #[test]
    fn large_hull_and_body_count_are_not_capped() {
        let n = 129;
        let points: Vec<Vec3> = (0..n)
            .map(|i| {
                let y = 1.0 - 2.0 * (i as f32 + 0.5) / n as f32;
                let r = (1.0 - y * y).sqrt();
                let a = i as f32 * 2.399_963;
                Vec3::new(r * a.cos(), y, r * a.sin())
            })
            .collect();
        let hull = Shape::convex_hull(&points).unwrap();
        let Shape::Hull { faces, .. } = &hull else {
            unreachable!()
        };
        assert!(faces.len() > 64);
        let settings = Settings {
            frames: 1,
            substeps: 1,
            iterations: 1,
            budget_bytes: 2 << 30,
            ..Settings::default()
        };
        let bodies: Vec<Body> = std::iter::once(Body::new(hull, Vec3::ZERO, 1.0))
            .chain((1..70_000).map(|_| ball()))
            .collect();
        assert!(estimate_bytes(&bodies, settings).is_ok());
    }
}
