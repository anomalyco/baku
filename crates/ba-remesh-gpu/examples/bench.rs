//! Reproducible standalone wgpu benchmark for Baku's mesh remeshing, boolean and
//! decimation API (`ba_remesh_gpu`).
//!
//! Default suite:
//!   - 200,000-triangle sculpted closed sphere, 0.12 m diameter, remeshed at 2 mm
//!     and 1 mm with Dual Contour, plus 1 mm Surface Nets.
//!   - Two interlocking hard-surface closed gears, 100,000 triangles each and
//!     about 0.1 m diameter, combined at 1 mm with union and smooth_union.
//!   - The 200,000-triangle sphere decimated to 20,000 triangles with UVs,
//!     seams, boundaries and sharp features preserved.
//!
//! Inputs are generated deterministically in Rust with no external assets.
use anyhow::{Context, Result, ensure};
use ba_remesh_gpu::{Decimate, Mesh, Mode, Op, Settings, boolean, decimate, remesh};
use std::collections::HashMap;
use std::env;
use std::f32::consts::{PI, TAU};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

const SPHERE_DIAMETER_M: f32 = 0.12;
const SPHERE_RADIUS_M: f32 = SPHERE_DIAMETER_M * 0.5;
const SPHERE_SLICES: usize = 400;
const SPHERE_STACKS: usize = 251;
const SPHERE_TRIS: usize = 2 * SPHERE_SLICES * (SPHERE_STACKS - 1); // 200,000

const GEAR_TEETH: usize = 20;
const GEAR_PROFILE_POINTS: usize = 1_000;
const GEAR_RADIAL_RINGS: usize = 24;
const GEAR_TRIS: usize = 4 * GEAR_PROFILE_POINTS * (GEAR_RADIAL_RINGS + 1); // 100,000
const GEAR_CENTER_DISTANCE_M: f32 = 0.088;
const GEAR_ROOT_RADIUS_M: f32 = 0.040;
const GEAR_TIP_RADIUS_M: f32 = 0.050;

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
}

fn init_gpu() -> Result<Gpu> {
    let backend = if cfg!(target_os = "macos") {
        wgpu::Backends::METAL
    } else if cfg!(windows) {
        wgpu::Backends::DX12
    } else {
        wgpu::Backends::VULKAN
    };
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = backend;
    #[cfg(windows)]
    if let Some(compiler) = wgpu::Dx12Compiler::from_env() {
        desc.backend_options.dx12.shader_compiler = compiler;
    }
    let instance = wgpu::Instance::new(desc);
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
        ..Default::default()
    }))
    .context("request hardware wgpu adapter")?;
    let info = adapter.get_info();
    ensure!(
        info.device_type != wgpu::DeviceType::Cpu,
        "hardware adapter required, got CPU adapter {:?}",
        info.name
    );
    eprintln!(
        "adapter: {} ({:?}, {:?})",
        info.name, info.backend, info.device_type
    );
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("ba-remesh-gpu bench"),
        ..Default::default()
    }))
    .context("request wgpu device")?;
    Ok(Gpu { device, queue })
}

fn write_obj(path: &Path, mesh: &Mesh, object_name: &str) -> Result<()> {
    let file = File::create(path).with_context(|| format!("create {}", path.display()))?;
    let mut writer = BufWriter::new(file);
    writeln!(writer, "# Baku ba-remesh-gpu benchmark mesh")?;
    writeln!(writer, "o {}", object_name)?;
    for p in &mesh.positions {
        writeln!(writer, "v {:.9} {:.9} {:.9}", p[0], p[1], p[2])?;
    }

    let has_uvs = !mesh.uvs.is_empty();
    let mut face_vt: Vec<[u32; 3]> = Vec::new();
    if has_uvs {
        let mut vt_list: Vec<[f32; 2]> = Vec::with_capacity(mesh.triangles.len());
        let mut vt_map: HashMap<(u32, u32, u32), u32> =
            HashMap::with_capacity(mesh.triangles.len());
        face_vt.reserve(mesh.triangles.len());
        for (ti, tri) in mesh.triangles.iter().enumerate() {
            let mut ids = [0u32; 3];
            for corner in 0..3 {
                let uv = mesh.uvs[ti][corner];
                let key = (tri[corner], uv[0].to_bits(), uv[1].to_bits());
                let id = match vt_map.get(&key) {
                    Some(&id) => id,
                    None => {
                        let id = (vt_list.len() + 1) as u32;
                        vt_list.push(uv);
                        vt_map.insert(key, id);
                        id
                    }
                };
                ids[corner] = id;
            }
            face_vt.push(ids);
        }
        for uv in &vt_list {
            writeln!(writer, "vt {:.9} {:.9}", uv[0], uv[1])?;
        }
    }

    let has_materials = mesh.materials.len() == mesh.triangles.len();
    let mut current_material = None;
    for (ti, tri) in mesh.triangles.iter().enumerate() {
        if has_materials && current_material != Some(mesh.materials[ti]) {
            current_material = Some(mesh.materials[ti]);
            writeln!(writer, "usemtl mat{}", mesh.materials[ti])?;
        }
        if has_uvs {
            let vt = face_vt[ti];
            writeln!(
                writer,
                "f {}/{} {}/{} {}/{}",
                tri[0] + 1,
                vt[0],
                tri[1] + 1,
                vt[1],
                tri[2] + 1,
                vt[2]
            )?;
        } else {
            writeln!(writer, "f {} {} {}", tri[0] + 1, tri[1] + 1, tri[2] + 1)?;
        }
    }
    writer.flush()?;
    Ok(())
}

fn sculpt_radius(direction: [f32; 3]) -> f32 {
    let [x, y, z] = direction;
    let displacement = 0.095 * (3.0 * x).sin() * (2.0 * y).cos() * (3.0 * z + 0.3).sin()
        + 0.055 * (4.0 * y + z + 0.7).sin() * (3.0 * x - 2.0 * z + 0.4).cos()
        + 0.030 * (5.0 * z + 2.0 * x - 0.2).cos() * (4.0 * x + 3.0 * y + 1.1).sin()
        + 0.020 * (2.0 * x - 3.0 * y + 4.0 * z).sin()
        + 0.040 * (x * z + 0.5 * x * y - 0.25 * y * z);
    SPHERE_RADIUS_M * (1.0 + displacement)
}

fn sphere_point(direction: [f32; 3]) -> [f32; 3] {
    let r = sculpt_radius(direction);
    [direction[0] * r, direction[1] * r, direction[2] * r]
}

fn generate_sculpt_sphere() -> Result<Mesh> {
    let slices = SPHERE_SLICES;
    let stacks = SPHERE_STACKS;
    let ring_stride = slices;
    let vertex_count = 1 + (stacks - 1) * slices + 1;
    let mut positions: Vec<[f32; 3]> = Vec::with_capacity(vertex_count);
    positions.push(sphere_point([0.0, 0.0, 1.0]));
    for r in 1..stacks {
        let phi = PI * r as f32 / stacks as f32;
        let sin_phi = phi.sin();
        let cos_phi = phi.cos();
        for j in 0..slices {
            let theta = TAU * j as f32 / slices as f32;
            positions.push(sphere_point([
                sin_phi * theta.cos(),
                sin_phi * theta.sin(),
                cos_phi,
            ]));
        }
    }
    positions.push(sphere_point([0.0, 0.0, -1.0]));

    // Centre the sculpt and normalise its largest bounding extent to exactly 0.12 m.
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for p in &positions {
        for axis in 0..3 {
            min[axis] = min[axis].min(p[axis]);
            max[axis] = max[axis].max(p[axis]);
        }
    }
    let center = [
        (min[0] + max[0]) * 0.5,
        (min[1] + max[1]) * 0.5,
        (min[2] + max[2]) * 0.5,
    ];
    let extent = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
    let scale = SPHERE_DIAMETER_M / extent[0].max(extent[1]).max(extent[2]);
    for p in &mut positions {
        for axis in 0..3 {
            p[axis] = (p[axis] - center[axis]) * scale;
        }
    }

    let north = 0u32;
    let south = (positions.len() - 1) as u32;
    let ring_index = |r: usize, j: usize| -> u32 { 1 + ((r - 1) * ring_stride + j) as u32 };
    let u_of = |j: usize| -> f32 { j as f32 / slices as f32 };

    let mut triangles: Vec<[u32; 3]> = Vec::with_capacity(SPHERE_TRIS);
    let mut uvs: Vec<[[f32; 2]; 3]> = Vec::with_capacity(SPHERE_TRIS);

    let v_first_ring = 1.0 - 1.0 / stacks as f32;
    for j in 0..slices {
        let j1 = (j + 1) % slices;
        triangles.push([north, ring_index(1, j), ring_index(1, j1)]);
        uvs.push([
            [(j as f32 + 0.5) / slices as f32, 1.0],
            [u_of(j), v_first_ring],
            [u_of(j + 1), v_first_ring],
        ]);
    }
    for r in 1..(stacks - 1) {
        let vu = 1.0 - r as f32 / stacks as f32;
        let vl = 1.0 - (r + 1) as f32 / stacks as f32;
        for j in 0..slices {
            let j1 = (j + 1) % slices;
            let uj = u_of(j);
            let uj1 = u_of(j + 1);
            let upper_j = ring_index(r, j);
            let upper_j1 = ring_index(r, j1);
            let lower_j = ring_index(r + 1, j);
            let lower_j1 = ring_index(r + 1, j1);
            triangles.push([upper_j, lower_j, lower_j1]);
            uvs.push([[uj, vu], [uj, vl], [uj1, vl]]);
            triangles.push([upper_j, lower_j1, upper_j1]);
            uvs.push([[uj, vu], [uj1, vl], [uj1, vu]]);
        }
    }
    let last_ring = stacks - 1;
    let v_last_ring = 1.0 - last_ring as f32 / stacks as f32;
    for j in 0..slices {
        let j1 = (j + 1) % slices;
        triangles.push([ring_index(last_ring, j), south, ring_index(last_ring, j1)]);
        uvs.push([
            [u_of(j), v_last_ring],
            [(j as f32 + 0.5) / slices as f32, 0.0],
            [u_of(j + 1), v_last_ring],
        ]);
    }
    ensure!(
        triangles.len() == SPHERE_TRIS,
        "sculpt sphere generated {} triangles, expected {}",
        triangles.len(),
        SPHERE_TRIS
    );

    // Two material regions crossing the sculpt to exercise attribute transfer.
    let materials: Vec<u32> = triangles
        .iter()
        .map(|tri| {
            let a = positions[tri[0] as usize];
            let b = positions[tri[1] as usize];
            let c = positions[tri[2] as usize];
            let cx = (a[0] + b[0] + c[0]) / 3.0;
            let cz = (a[2] + b[2] + c[2]) / 3.0;
            if cz > 0.010 && cx > -0.010 { 1 } else { 0 }
        })
        .collect();

    Ok(Mesh {
        positions,
        triangles,
        uvs,
        materials,
    })
}

struct GearSpec {
    name: &'static str,
    center_x: f32,
    phase: f32,
    hole_radius: f32,
    thickness: f32,
    material: u32,
}

fn gear_radius(theta: f32, teeth: usize, phase: f32) -> f32 {
    let p = (teeth as f32 * theta / TAU - phase).rem_euclid(1.0);
    let flank = if p < 0.28 {
        0.0
    } else if p < 0.40 {
        (p - 0.28) / 0.12
    } else if p < 0.60 {
        1.0
    } else if p < 0.72 {
        (0.72 - p) / 0.12
    } else {
        0.0
    };
    GEAR_ROOT_RADIUS_M + (GEAR_TIP_RADIUS_M - GEAR_ROOT_RADIUS_M) * flank
}

fn generate_gear(spec: &GearSpec) -> Result<Mesh> {
    let n = GEAR_PROFILE_POINTS;
    let rings = GEAR_RADIAL_RINGS;
    let top_base = 0usize;
    let bottom_base = (rings + 1) * n;
    let vertex_count = 2 * (rings + 1) * n;

    let mut angles = Vec::with_capacity(n);
    let mut outer_radii = Vec::with_capacity(n);
    for j in 0..n {
        let theta = TAU * j as f32 / n as f32;
        angles.push(theta);
        outer_radii.push(gear_radius(theta, GEAR_TEETH, spec.phase));
    }

    let mut positions: Vec<[f32; 3]> = Vec::with_capacity(vertex_count);
    for z in [spec.thickness * 0.5, -spec.thickness * 0.5] {
        for t in 0..=rings {
            let f = t as f32 / rings as f32;
            for j in 0..n {
                let r = spec.hole_radius + (outer_radii[j] - spec.hole_radius) * f;
                positions.push([spec.center_x + r * angles[j].cos(), r * angles[j].sin(), z]);
            }
        }
    }
    ensure!(
        positions.len() == vertex_count,
        "gear vertex count mismatch"
    );

    let top_index = |t: usize, j: usize| -> u32 { (top_base + t * n + j) as u32 };
    let bottom_index = |t: usize, j: usize| -> u32 { (bottom_base + t * n + j) as u32 };

    let mut triangles: Vec<[u32; 3]> = Vec::with_capacity(GEAR_TRIS);
    let mut uvs: Vec<[[f32; 2]; 3]> = Vec::with_capacity(GEAR_TRIS);

    let mut push_tri = |a: u32, b: u32, c: u32, uva: [f32; 2], uvb: [f32; 2], uvc: [f32; 2]| {
        triangles.push([a, b, c]);
        uvs.push([uva, uvb, uvc]);
    };

    // Top annulus (normal +Z).
    for t in 0..rings {
        let vt0 = t as f32 / rings as f32;
        let vt1 = (t + 1) as f32 / rings as f32;
        for j in 0..n {
            let j1 = (j + 1) % n;
            let uj = j as f32 / n as f32;
            let uj1 = (j + 1) as f32 / n as f32;
            let in_j = top_index(t, j);
            let in_j1 = top_index(t, j1);
            let out_j = top_index(t + 1, j);
            let out_j1 = top_index(t + 1, j1);
            push_tri(in_j, out_j, out_j1, [uj, vt0], [uj, vt1], [uj1, vt1]);
            push_tri(in_j, out_j1, in_j1, [uj, vt0], [uj1, vt1], [uj1, vt0]);
        }
    }
    // Bottom annulus (normal -Z).
    for t in 0..rings {
        let vt0 = t as f32 / rings as f32;
        let vt1 = (t + 1) as f32 / rings as f32;
        for j in 0..n {
            let j1 = (j + 1) % n;
            let uj = j as f32 / n as f32;
            let uj1 = (j + 1) as f32 / n as f32;
            let in_j = bottom_index(t, j);
            let in_j1 = bottom_index(t, j1);
            let out_j = bottom_index(t + 1, j);
            let out_j1 = bottom_index(t + 1, j1);
            push_tri(in_j, out_j1, out_j, [uj, vt0], [uj1, vt1], [uj, vt1]);
            push_tri(in_j, in_j1, out_j1, [uj, vt0], [uj1, vt0], [uj1, vt1]);
        }
    }
    // Outer toothed wall (normal radially outward).
    for j in 0..n {
        let j1 = (j + 1) % n;
        let uj = j as f32 / n as f32;
        let uj1 = (j + 1) as f32 / n as f32;
        let top_j = top_index(rings, j);
        let top_j1 = top_index(rings, j1);
        let bot_j = bottom_index(rings, j);
        let bot_j1 = bottom_index(rings, j1);
        push_tri(top_j, bot_j, bot_j1, [uj, 1.0], [uj, 0.0], [uj1, 0.0]);
        push_tri(top_j, bot_j1, top_j1, [uj, 1.0], [uj1, 0.0], [uj1, 1.0]);
    }
    // Inner bore wall (normal radially inward).
    for j in 0..n {
        let j1 = (j + 1) % n;
        let uj = j as f32 / n as f32;
        let uj1 = (j + 1) as f32 / n as f32;
        let top_j = top_index(0, j);
        let top_j1 = top_index(0, j1);
        let bot_j = bottom_index(0, j);
        let bot_j1 = bottom_index(0, j1);
        push_tri(top_j, bot_j1, bot_j, [uj, 1.0], [uj1, 0.0], [uj, 0.0]);
        push_tri(top_j, top_j1, bot_j1, [uj, 1.0], [uj1, 1.0], [uj1, 0.0]);
    }
    ensure!(
        triangles.len() == GEAR_TRIS,
        "gear {} generated {} triangles, expected {}",
        spec.name,
        triangles.len(),
        GEAR_TRIS
    );
    let materials = vec![spec.material; triangles.len()];

    Ok(Mesh {
        positions,
        triangles,
        uvs,
        materials,
    })
}

fn signed_volume_m3(mesh: &Mesh) -> f64 {
    let mut volume6 = 0.0f64;
    for tri in &mesh.triangles {
        let a = mesh.positions[tri[0] as usize];
        let b = mesh.positions[tri[1] as usize];
        let c = mesh.positions[tri[2] as usize];
        let a = glam::DVec3::new(a[0] as f64, a[1] as f64, a[2] as f64);
        let b = glam::DVec3::new(b[0] as f64, b[1] as f64, b[2] as f64);
        let c = glam::DVec3::new(c[0] as f64, c[1] as f64, c[2] as f64);
        volume6 += a.dot(b.cross(c));
    }
    volume6 / 6.0
}

fn main() -> Result<()> {
    let dir = env::var_os("BA_REMESH_OBJ_DIR").map(PathBuf::from);
    let report = |name: &str, m: &Mesh| -> Result<()> {
        ba_remesh_gpu::check_closed(m)?;
        println!(
            "{name}: {} tris, {:.4} cm³",
            m.triangles.len(),
            signed_volume_m3(m) * 1e6
        );
        if let Some(d) = &dir {
            fs::create_dir_all(d)?;
            write_obj(&d.join(format!("{name}.obj")), m, name)?;
        }
        Ok(())
    };
    let sculpt = generate_sculpt_sphere()?;
    let a = generate_gear(&GearSpec {
        name: "gear_a",
        center_x: -GEAR_CENTER_DISTANCE_M * 0.5,
        phase: 0.5,
        hole_radius: 0.010,
        thickness: 0.016,
        material: 0,
    })?;
    let b = generate_gear(&GearSpec {
        name: "gear_b",
        center_x: GEAR_CENTER_DISTANCE_M * 0.5,
        phase: 0.,
        hole_radius: 0.014,
        thickness: 0.014,
        material: 1,
    })?;
    report("input_sculpt_200k", &sculpt)?;
    report("input_gear_a", &a)?;
    report("input_gear_b", &b)?;
    if env::args().any(|a| a == "--inputs-only") {
        return Ok(());
    }
    let repeat: usize = env::var("BA_REMESH_REPEAT")
        .unwrap_or_else(|_| "3".into())
        .parse()?;
    ensure!((1..=100).contains(&repeat), "repeat must be 1..100");
    let bench = |name: &str, run: &dyn Fn() -> Result<Mesh>| -> Result<Mesh> {
        let mut times = Vec::new();
        let mut output = None;
        for _ in 0..repeat {
            let start = Instant::now();
            let mesh = run()?;
            times.push(start.elapsed().as_secs_f64() * 1e3);
            if let Some(prev) = &output {
                ensure!(prev == &mesh, "non-deterministic {name}");
            }
            output = Some(mesh);
        }
        times.sort_by(f64::total_cmp);
        let mesh = output.unwrap();
        report(name, &mesh)?;
        println!("median {:.3} ms ({times:.3?})", times[repeat / 2]);
        Ok(mesh)
    };
    let Gpu { device, queue } = init_gpu()?;
    let settings = Settings {
        voxel_size: 0.001,
        smooth_radius: 0.002,
        ..Default::default()
    };
    for (pitch, mode, suffix) in [
        (2, Mode::DualContour, "dual_contour"),
        (1, Mode::DualContour, "dual_contour"),
        (1, Mode::SurfaceNets, "surface_nets"),
    ] {
        let s = Settings {
            voxel_size: pitch as f32 * 0.001,
            mode,
            ..settings
        };
        let out = bench(
            &format!("result_mesh_remesh_sculpt_200k_{pitch}mm_{suffix}"),
            &|| remesh(&device, &queue, &sculpt, s),
        )?;
        let error = (signed_volume_m3(&out) / signed_volume_m3(&sculpt) - 1.).abs();
        let distance = ba_remesh_gpu::sampled_chamfer(&sculpt, &out, s.voxel_size)?;
        println!(
            "volume error {:.4}%, Chamfer {:.5} voxels",
            error * 100.,
            distance
        );
        ensure!(
            error < 0.02 && distance < 0.5,
            "remesh accuracy outside tolerance"
        );
    }
    for (op, name) in [(Op::Union, "union"), (Op::SmoothUnion, "smooth_union")] {
        bench(
            &format!("result_mesh_boolean_gear_a_gear_b_{name}_1mm_r2mm"),
            &|| boolean(&device, &queue, &a, &b, op, settings),
        )?;
    }
    if dir.is_some() {
        report(
            "result_gear_dual_contour",
            &remesh(&device, &queue, &a, settings)?,
        )?;
    }
    let lod = bench("result_mesh_decimate_sculpt_200k_target20000", &|| {
        decimate(
            &sculpt,
            Decimate {
                target_tris: 20_000,
                preserve_uv_seams: true,
                preserve_boundaries: true,
                preserve_sharp: true,
            },
        )
    })?;
    ensure!(
        lod.triangles.len() == 20_000 && lod.uvs.len() == 20_000,
        "incorrect LOD"
    );
    Ok(())
}

#[test]
#[ignore = "requires a hardware compute adapter"]
fn a_single_crack_does_not_disable_bvh_pruning() -> Result<()> {
    let Gpu { device, queue } = init_gpu()?;
    let mut mesh = generate_sculpt_sphere()?;
    let index = mesh.triangles[50_000][0];
    let mut displaced = mesh.positions[index as usize];
    displaced[0] += 1.0e-7;
    mesh.triangles[50_000][0] = mesh.positions.len() as u32;
    mesh.positions.push(displaced);
    let start = Instant::now();
    let out = remesh(
        &device,
        &queue,
        &mesh,
        Settings {
            voxel_size: 0.001,
            ..Default::default()
        },
    )?;
    eprintln!("200k sculpt with 0.1 µm seam: {:?}", start.elapsed());
    ba_remesh_gpu::check_closed(&out)?;
    ensure!(
        (signed_volume_m3(&out) / signed_volume_m3(&mesh) - 1.).abs() < 0.02,
        "cracked sphere volume drift"
    );
    Ok(())
}
