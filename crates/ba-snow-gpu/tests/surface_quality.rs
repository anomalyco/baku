//! Geometric and visual quality tests for sloped snow covers, sub-cell stain
//! perimeter smoothness, and seamless terrain boundary feathering.

use std::collections::HashMap;

use ba_fluid_gpu::gpu_context::GpuContext;
use ba_snow_gpu::{
    Cover, SnowConfig, SnowMesh, SnowSceneConfig, SnowSession, SnowSolver, Surface,
    cover::{CoverConfig, Receiver, sample_cover},
};

fn gpu() -> bool {
    GpuContext::acquire().is_ok()
}

fn sloped_plane(half: f32, angle_deg: f32) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let t = angle_deg.to_radians().tan();
    let v = vec![
        [-half, -half, -half * t],
        [half, -half, half * t],
        [half, half, half * t],
        [-half, half, -half * t],
    ];
    let tris = vec![[0, 1, 2], [0, 2, 3]];
    (v, tris)
}

fn percentile(sorted: &[f32], q: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f32 * q).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn assert_closed_non_degenerate(mesh: &SnowMesh, label: &str) {
    assert!(!mesh.positions.is_empty(), "{label}: empty mesh");
    assert_eq!(mesh.indices.len() % 3, 0, "{label}: non-triangle index len");
    let mut edges: HashMap<(u32, u32), i32> = HashMap::new();
    let mut degen = 0usize;
    for &[i0, i1, i2] in mesh.indices.as_chunks::<3>().0 {
        let a = glam::DVec3::from(mesh.positions[i0 as usize].map(f64::from));
        let b = glam::DVec3::from(mesh.positions[i1 as usize].map(f64::from));
        let c = glam::DVec3::from(mesh.positions[i2 as usize].map(f64::from));
        if (b - a).cross(c - a).length_squared() <= 0.0 {
            degen += 1;
        }
        for (u, v) in [(i0, i1), (i1, i2), (i2, i0)] {
            *edges.entry((u, v)).or_insert(0) += 1;
            *edges.entry((v, u)).or_insert(0) -= 1;
        }
    }
    let unpaired = edges.values().filter(|&&c| c != 0).count();
    assert_eq!(unpaired, 0, "{label}: {unpaired} unpaired half-edges");
    assert_eq!(degen, 0, "{label}: {degen} degenerate zero-area triangles");
}

struct SlopeMetrics {
    rms_detrend_cells: f32,
    rms_abs_cells: f32,
    shade_n_p95_deg: f32,
    face_n_p95_deg: f32,
    trench_wall_tilt_deg: f32,
    trench_width_cells: f32,
}

fn measure_slope(angle_deg: f32, cell: f32, depth: f32) -> SlopeMetrics {
    let (v, t) = sloped_plane(0.6, angle_deg);
    let receivers = [Receiver {
        vertices: &v,
        triangles: &t,
        holds_snow: true,
    }];
    let cfg = CoverConfig {
        depth_m: depth,
        min: [-0.40, -0.40],
        max: [0.40, 0.40],
        undulation: 0.0,
        ..Default::default()
    };
    let spacing = cell * 0.5;
    let mut particles = sample_cover(&receivers, &cfg, spacing).expect("sample cover");
    let tan_a = angle_deg.to_radians().tan();
    // Carve a crisp trench in y in [0.10, 0.22] leaving y in [-0.22, 0.02] untouched.
    particles.retain(|p| {
        let zg = p.position[0] * tan_a;
        !(p.position[1] > 0.10 && p.position[1] < 0.22 && p.position[2] > zg + 0.025)
    });

    let mut solver = SnowSolver::new(SnowConfig {
        cell,
        min: [-0.6, -0.6, -0.4],
        max: [0.6, 0.6, 0.5],
        ..Default::default()
    })
    .expect("solver");
    solver.add(&particles, true).expect("add");
    let mesh = solver.mesh().expect("mesh");
    assert_closed_non_degenerate(&mesh, &format!("slope_{angle_deg}"));

    let rad = angle_deg.to_radians();
    let exact_n = [-rad.sin(), 0.0, rad.cos()];
    let mut dzs = Vec::new();
    let mut n_errs = Vec::new();
    for (p, n) in mesh.positions.iter().zip(&mesh.normals) {
        if p[0].abs() < 0.22 && p[1] > -0.22 && p[1] < 0.02 && n[2] > 0.5 {
            let zg = p[0] * tan_a;
            if p[2] > zg + depth * 0.5 {
                dzs.push(p[2] - (zg + depth));
                let dot =
                    (n[0] * exact_n[0] + n[1] * exact_n[1] + n[2] * exact_n[2]).clamp(-1.0, 1.0);
                n_errs.push(dot.acos().to_degrees());
            }
        }
    }
    assert!(dzs.len() > 500, "too few interior slope samples");
    let mean_dz = dzs.iter().sum::<f32>() / dzs.len() as f32;
    let rms_detrend =
        (dzs.iter().map(|d| (d - mean_dz).powi(2)).sum::<f32>() / dzs.len() as f32).sqrt();
    let rms_abs = (dzs.iter().map(|d| d * d).sum::<f32>() / dzs.len() as f32).sqrt();
    let ptp = dzs.iter().copied().fold(f32::NEG_INFINITY, f32::max)
        - dzs.iter().copied().fold(f32::INFINITY, f32::min);
    n_errs.sort_by(f32::total_cmp);

    let mut f_errs = Vec::new();
    for &[i0, i1, i2] in mesh.indices.as_chunks::<3>().0 {
        let a = glam::Vec3::from(mesh.positions[i0 as usize]);
        let b = glam::Vec3::from(mesh.positions[i1 as usize]);
        let c = glam::Vec3::from(mesh.positions[i2 as usize]);
        let m = (a + b + c) / 3.0;
        let fnrm = (b - a).cross(c - a).normalize_or_zero();
        if m.x.abs() < 0.22
            && m.y > -0.22
            && m.y < 0.02
            && fnrm.z > 0.5
            && m.z > m.x * tan_a + depth * 0.5
        {
            let dot =
                (fnrm.x * exact_n[0] + fnrm.y * exact_n[1] + fnrm.z * exact_n[2]).clamp(-1.0, 1.0);
            f_errs.push(dot.acos().to_degrees());
        }
    }
    f_errs.sort_by(f32::total_cmp);

    // Trench wall sharpness near y = 0.10.
    let mut wall_max_tilt = 0.0f32;
    let mut y_high = f32::NEG_INFINITY;
    let mut y_low = f32::INFINITY;
    let mut trench_floor = f32::INFINITY;
    for (p, n) in mesh.positions.iter().zip(&mesh.normals) {
        if p[0].abs() < 0.15 && p[1] > 0.05 && p[1] < 0.16 {
            let h = p[2] - p[0] * tan_a;
            if h > 0.01 && n[2] > -0.2 {
                let tilt = n[1].abs().clamp(0.0, 1.0).asin().to_degrees();
                if p[1] > 0.07 && p[1] < 0.13 && h > 0.03 && h < depth - 0.005 {
                    wall_max_tilt = wall_max_tilt.max(tilt);
                }
                if p[1] > 0.13 && p[1] < 0.18 && n[2] > 0.5 {
                    trench_floor = trench_floor.min(h);
                }
            }
        }
    }
    let h_top = depth + mean_dz;
    let h_bot = trench_floor.min(0.035);
    let h90 = h_bot + 0.9 * (h_top - h_bot);
    let h10 = h_bot + 0.1 * (h_top - h_bot);
    for (p, n) in mesh.positions.iter().zip(&mesh.normals) {
        if p[0].abs() < 0.15 && p[1] > 0.05 && p[1] < 0.16 && n[2] > 0.1 {
            let h = p[2] - p[0] * tan_a;
            if h >= h90 {
                y_high = y_high.max(p[1]);
            }
            if h <= h10 && h > 0.01 {
                y_low = y_low.min(p[1]);
            }
        }
    }
    let width_cells = (y_low - y_high).max(0.0) / cell;
    let shade_p95 = percentile(&n_errs, 0.95);
    let face_p95 = percentile(&f_errs, 0.95);
    eprintln!(
        "SLOPE {angle_deg:.0}deg (n={}): mean_dz={:.4}*cell rms_detrend={:.4}*cell ({:.3}mm) rms_abs={:.4}*cell ptp={:.4}*cell | shade_n p50={:.2}deg p95={:.2}deg max={:.2}deg | face_n p95={:.2}deg | trench_wall_tilt={:.1}deg width={:.2}*cell",
        dzs.len(),
        mean_dz / cell,
        rms_detrend / cell,
        rms_detrend * 1000.0,
        rms_abs / cell,
        ptp / cell,
        percentile(&n_errs, 0.50),
        shade_p95,
        percentile(&n_errs, 1.0),
        face_p95,
        wall_max_tilt,
        width_cells,
    );
    SlopeMetrics {
        rms_detrend_cells: rms_detrend / cell,
        rms_abs_cells: rms_abs / cell,
        shade_n_p95_deg: shade_p95,
        face_n_p95_deg: face_p95,
        trench_wall_tilt_deg: wall_max_tilt,
        trench_width_cells: width_cells,
    }
}

#[test]
fn sloped_covers_have_no_contour_terracing_and_keep_crisp_trench() {
    if !gpu() {
        return;
    }
    for angle in [5.0f32, 10.0, 20.0, 25.0] {
        let m = measure_slope(angle, 0.014, 0.08);
        assert!(
            m.rms_detrend_cells < 0.08 && m.rms_abs_cells < 0.08,
            "{angle}deg height RMSE too large: detrend={:.4}*cell abs={:.4}*cell",
            m.rms_detrend_cells,
            m.rms_abs_cells
        );
        assert!(
            m.shade_n_p95_deg < 2.0,
            "{angle}deg shading normal p95 {:.2}deg >= 2.0deg",
            m.shade_n_p95_deg
        );
        assert!(
            m.face_n_p95_deg < 2.0,
            "{angle}deg geometric face normal p95 {:.2}deg >= 2.0deg",
            m.face_n_p95_deg
        );
        assert!(
            m.trench_wall_tilt_deg > 80.0 && m.trench_width_cells < 1.0,
            "{angle}deg trench lost sharpness: tilt={:.1}deg width={:.2}*cell",
            m.trench_wall_tilt_deg,
            m.trench_width_cells
        );
    }
}

struct StainMetrics {
    std_r_mm: f32,
    d2_rms_mm: f32,
    tang_p95_deg: f32,
    black_halo_edges: usize,
    halo_edges: usize,
    outer_stained: usize,
}

fn measure_stain_contour(
    cell: f32,
    radius: f32,
    quantize_to_cell: bool,
    iso: f32,
    step_first: bool,
    label: &str,
) -> StainMetrics {
    let (v, t) = sloped_plane(0.5, 0.0);
    let receivers = [Receiver {
        vertices: &v,
        triangles: &t,
        holds_snow: true,
    }];
    let cfg = CoverConfig {
        depth_m: 0.07,
        min: [-0.30, -0.30],
        max: [0.30, 0.30],
        undulation: 0.0,
        ..Default::default()
    };
    let particles = sample_cover(&receivers, &cfg, cell * 0.5).expect("cover");
    let mut solver = SnowSolver::new(SnowConfig {
        cell,
        min: [-0.5, -0.5, -0.15],
        max: [0.5, 0.5, 0.30],
        ..Default::default()
    })
    .expect("solver");
    solver.add(&particles, true).expect("add");
    if step_first {
        solver.step_frame().expect("step");
    } else {
        // Verify frame-0 coupled meshing works before any step_frame().
        let _ = solver.mesh().expect("initial sort");
    }
    let pts = solver.read_particles().expect("read_particles");
    let ws: Vec<[f32; 5]> = pts
        .iter()
        .map(|p| {
            let (x, y) = if quantize_to_cell {
                (
                    ((p.position[0] / cell).floor() + 0.5) * cell,
                    ((p.position[1] / cell).floor() + 0.5) * cell,
                )
            } else {
                (p.position[0], p.position[1])
            };
            let r = x.hypot(y);
            let near_top = p.position[2] > 0.07 - 2.0 * cell;
            if r <= radius && near_top {
                [0.85, 0.92, 0.35, 0.015, 0.012]
            } else {
                [0.05, 0.0, 0.0, 0.0, 0.0]
            }
        })
        .collect();
    solver.write_wet_stain(&ws).expect("write_wet_stain");
    let mesh = solver.mesh().expect("stained mesh");

    let mut samples: Vec<(f32, f32)> = Vec::new();
    let mut segs: Vec<([f32; 2], [f32; 2])> = Vec::new();
    let mut black_halo_edges = 0usize;
    let mut halo_edges = 0usize;
    for &[i0, i1, i2] in mesh.indices.as_chunks::<3>().0 {
        let ids = [i0 as usize, i1 as usize, i2 as usize];
        if ids
            .iter()
            .any(|&i| mesh.normals[i][2] < 0.7 || mesh.positions[i][2] < 0.04)
        {
            continue;
        }
        let mut pts_iso = Vec::new();
        for (a, b) in [(ids[0], ids[1]), (ids[1], ids[2]), (ids[2], ids[0])] {
            let sa = mesh.stain[a][3];
            let sb = mesh.stain[b][3];
            if (sa > 0.0 && sb == 0.0) || (sb > 0.0 && sa == 0.0) {
                halo_edges += 1;
                let z = if sa == 0.0 { a } else { b };
                let rgb_len = (mesh.stain[z][0].powi(2)
                    + mesh.stain[z][1].powi(2)
                    + mesh.stain[z][2].powi(2))
                .sqrt();
                if rgb_len < 0.05 {
                    black_halo_edges += 1;
                }
            }
            if (sa < iso) != (sb < iso) {
                let u = (iso - sa) / (sb - sa);
                let pa = mesh.positions[a];
                let pb = mesh.positions[b];
                pts_iso.push([pa[0] + u * (pb[0] - pa[0]), pa[1] + u * (pb[1] - pa[1])]);
            }
        }
        if pts_iso.len() == 2 {
            let m = [
                0.5 * (pts_iso[0][0] + pts_iso[1][0]),
                0.5 * (pts_iso[0][1] + pts_iso[1][1]),
            ];
            samples.push((m[1].atan2(m[0]), m[0].hypot(m[1])));
            segs.push((pts_iso[0], pts_iso[1]));
        }
    }
    const BINS: usize = 120;
    let mut sum = [0.0f32; BINS];
    let mut cnt = [0u32; BINS];
    for &(th, r) in &samples {
        let u = (th + std::f32::consts::PI) / std::f32::consts::TAU;
        let b = ((u * BINS as f32).floor() as usize).min(BINS - 1);
        sum[b] += r;
        cnt[b] += 1;
    }
    let rb: Vec<f32> = (0..BINS)
        .filter(|&b| cnt[b] > 0)
        .map(|b| sum[b] / cnt[b] as f32)
        .collect();
    assert!(
        rb.len() >= 115,
        "{label}: incomplete contour ({} bins)",
        rb.len()
    );
    let mean_r = rb.iter().sum::<f32>() / rb.len() as f32;
    let std_r = (rb.iter().map(|r| (r - mean_r).powi(2)).sum::<f32>() / rb.len() as f32).sqrt();
    let ptp_r = rb.iter().copied().fold(f32::NEG_INFINITY, f32::max)
        - rb.iter().copied().fold(f32::INFINITY, f32::min);
    let mut d2_sq = 0.0f32;
    let mut d2_max = 0.0f32;
    for i in 0..rb.len() {
        let prev = rb[(i + rb.len() - 1) % rb.len()];
        let cur = rb[i];
        let next = rb[(i + 1) % rb.len()];
        let d2 = (next - 2.0 * cur + prev).abs();
        d2_sq += d2 * d2;
        d2_max = d2_max.max(d2);
    }
    let d2_rms = (d2_sq / rb.len() as f32).sqrt();
    let mut tang_errs = Vec::new();
    for &(a, b) in &segs {
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let len = dx.hypot(dy);
        if len < 1e-4 {
            continue;
        }
        let mx = 0.5 * (a[0] + b[0]);
        let my = 0.5 * (a[1] + b[1]);
        let mr = mx.hypot(my).max(1e-6);
        let cos_t = ((dx * (-my / mr) + dy * (mx / mr)) / len)
            .abs()
            .clamp(0.0, 1.0);
        tang_errs.push(cos_t.acos().to_degrees());
    }
    tang_errs.sort_by(f32::total_cmp);
    // Every wetted top-surface vertex of a pigmented pool must carry pigment
    // stain (wetness must never outrun stain into an unstained grey ring).
    let grey_wet_ring = mesh
        .positions
        .iter()
        .enumerate()
        .filter(|&(i, p)| {
            mesh.normals[i][2] > 0.7
                && p[2] > 0.04
                && mesh.surface[i][2] > 0.12
                && mesh.stain[i][3] < 0.02
        })
        .count();
    assert_eq!(
        grey_wet_ring, 0,
        "{label}: {grey_wet_ring} wet vertices outran pigment stain (grey rim)"
    );
    let outer_stained = mesh
        .positions
        .iter()
        .zip(&mesh.stain)
        .filter(|(p, st)| p[0].hypot(p[1]) > radius + 0.06 && st[3] > 0.02)
        .count();
    let tang_p95 = percentile(&tang_errs, 0.95);
    eprintln!(
        "STAIN {label} (iso={iso:.2}, segs={}): mean_r={:.2}mm std_r={:.3}mm ptp_r={:.3}mm d2_rms={:.3}mm d2_max={:.3}mm | tang_err p50={:.2}deg p95={:.2}deg | black_halo={black_halo_edges}/{halo_edges} outer={outer_stained}",
        segs.len(),
        mean_r * 1000.0,
        std_r * 1000.0,
        ptp_r * 1000.0,
        d2_rms * 1000.0,
        d2_max * 1000.0,
        percentile(&tang_errs, 0.50),
        tang_p95,
    );
    StainMetrics {
        std_r_mm: std_r * 1000.0,
        d2_rms_mm: d2_rms * 1000.0,
        tang_p95_deg: tang_p95,
        black_halo_edges,
        halo_edges,
        outer_stained,
    }
}

#[test]
fn stain_perimeter_on_14mm_snow_is_smooth_and_fringe_free() {
    if !gpu() {
        return;
    }
    let q35 = measure_stain_contour(0.014, 0.12, true, 0.35, true, "14mm_cell_quantized");
    let q15 = measure_stain_contour(0.014, 0.12, true, 0.15, true, "14mm_cell_quantized_rim");
    let ex = measure_stain_contour(0.014, 0.12, false, 0.35, false, "14mm_particle_exact_f0");

    // Baseline cell-quantized: d2_rms=2.075mm, tang_p95=42.96deg, black_halo=412/448.
    assert!(q35.d2_rms_mm < 0.75, "q35 d2_rms={:.3}mm", q35.d2_rms_mm);
    assert!(
        q35.tang_p95_deg < 20.0,
        "q35 tang_p95={:.2}deg",
        q35.tang_p95_deg
    );
    assert!(q35.std_r_mm < 2.5, "q35 std_r={:.3}mm", q35.std_r_mm);
    assert_eq!(q35.outer_stained, 0, "stain bled past 6 cm margin");

    // Baseline rim: d2_rms=2.401mm, tang_p95=45.54deg.
    assert!(q15.d2_rms_mm < 0.85, "q15 d2_rms={:.3}mm", q15.d2_rms_mm);
    assert!(
        q15.tang_p95_deg < 22.0,
        "q15 tang_p95={:.2}deg",
        q15.tang_p95_deg
    );

    // Baseline particle-exact: d2_rms=0.555mm, tang_p95=17.24deg.
    assert!(ex.d2_rms_mm < 0.25, "ex d2_rms={:.3}mm", ex.d2_rms_mm);
    assert!(
        ex.tang_p95_deg < 8.0,
        "ex tang_p95={:.2}deg",
        ex.tang_p95_deg
    );
    assert!(ex.std_r_mm < 0.9, "ex std_r={:.3}mm", ex.std_r_mm);

    for (name, m) in [("q35", &q35), ("q15", &q15), ("ex", &ex)] {
        assert!(m.halo_edges > 0, "{name}: expected zero-alpha halo edges");
        assert_eq!(
            m.black_halo_edges, 0,
            "{name}: {} black-fringe halo edges",
            m.black_halo_edges
        );
    }
}

fn check_feathered_boundary(angle_deg: f32, label: &str) {
    let cell = 0.014f32;
    let half = 0.30f32;
    let depth = 0.08f32;
    let feather = 0.10f32;
    let (v, t) = sloped_plane(0.8, angle_deg);
    let mut sess = SnowSession::new(SnowSceneConfig {
        solver: SnowConfig {
            cell,
            min: [-0.6, -0.6, -0.35],
            max: [0.6, 0.6, 0.45],
            ..Default::default()
        },
        covers: vec![Cover {
            surfaces: vec![Surface {
                vertices: v,
                triangles: t,
                holds_snow: true,
            }],
            config: CoverConfig {
                depth_m: depth,
                min: [-half, -half],
                max: [half, half],
                undulation: 0.0,
                feather_m: feather,
                ..Default::default()
            },
        }],
        ..Default::default()
    })
    .expect("session");
    let frame = sess.frame().expect("frame");
    let mesh = &frame.mesh;
    assert_closed_non_degenerate(mesh, label);

    let rad = angle_deg.to_radians();
    let tan_a = rad.tan();
    let exact_n = [-rad.sin(), 0.0, rad.cos()];
    let mut max_dz = 0.0f32;
    let mut max_nerr = 0.0f32;
    let mut max_above_any = 0.0f32;
    let mut rim_count = 0usize;
    let mut center_h = 0.0f32;
    let mut center_cnt = 0usize;
    const SECTORS: usize = 72;
    let mut sector_hit = [false; SECTORS];

    for (p, n) in mesh.positions.iter().zip(&mesh.normals) {
        let zg = p[0] * tan_a;
        let d_edge = (half - p[0].abs()).min(half - p[1].abs());
        if d_edge <= 0.5 * cell {
            // No vertex of any orientation may poke above the ground on the outer rim.
            max_above_any = max_above_any.max(p[2] - zg);
            if n[0] * exact_n[0] + n[1] * exact_n[1] + n[2] * exact_n[2] > 0.2 {
                let dz = (p[2] - zg).abs();
                let dot =
                    (n[0] * exact_n[0] + n[1] * exact_n[1] + n[2] * exact_n[2]).clamp(-1.0, 1.0);
                max_dz = max_dz.max(dz);
                max_nerr = max_nerr.max(dot.acos().to_degrees());
                rim_count += 1;
                let u = (p[1].atan2(p[0]) + std::f32::consts::PI) / std::f32::consts::TAU;
                let s = ((u * SECTORS as f32).floor() as usize).min(SECTORS - 1);
                sector_hit[s] = true;
            }
        } else if p[0].abs() < 0.12 && p[1].abs() < 0.12 && n[2] > 0.5 && p[2] > zg + depth * 0.5 {
            center_h += p[2] - zg;
            center_cnt += 1;
        }
    }
    let covered = sector_hit.iter().filter(|&&h| h).count();
    let mean_center = center_h / center_cnt.max(1) as f32;
    eprintln!(
        "BOUNDARY {label} (rim={rim_count}, sectors={covered}/{SECTORS}): max_dz={:.4}mm max_above_any={:.4}mm max_nerr={:.3}deg center_h={:.4}m",
        max_dz * 1000.0,
        max_above_any * 1000.0,
        max_nerr,
        mean_center,
    );
    assert!(rim_count > 100, "{label}: too few rim vertices");
    assert_eq!(covered, SECTORS, "{label}: gap in outer perimeter coverage");
    assert!(
        max_dz < 0.0005,
        "{label}: max_dz {:.4}mm >= 0.5mm",
        max_dz * 1000.0
    );
    assert!(
        max_above_any < 0.0005,
        "{label}: side/rim vertex poked {:.4}mm above ground",
        max_above_any * 1000.0
    );
    assert!(
        max_nerr < 2.0,
        "{label}: max_nerr {:.3}deg >= 2.0deg",
        max_nerr
    );
    assert!(
        (mean_center - depth).abs() < 0.003,
        "{label}: interior depth drifted ({mean_center:.4} vs {depth:.4})"
    );
}

#[test]
fn feathered_boundary_meets_flat_and_sloped_ground_seamlessly() {
    if !gpu() {
        return;
    }
    check_feathered_boundary(0.0, "flat_feathered");
    check_feathered_boundary(10.0, "slope10_feathered");
}

#[test]
fn steep_bank_holds_snow_smoothly_with_configured_slope_limit() {
    // 65 deg banked verge is bare under default 58 deg, smoothly covered at 78 deg.
    let (v, t) = sloped_plane(0.4, 65.0);
    let receivers = [Receiver {
        vertices: &v,
        triangles: &t,
        holds_snow: true,
    }];
    let cfg = CoverConfig {
        depth_m: 0.08,
        min: [-0.25, -0.25],
        max: [0.25, 0.25],
        max_slope_deg: 78.0,
        undulation: 0.0,
        ..Default::default()
    };
    let pts = sample_cover(&receivers, &cfg, 0.01).expect("steep bank cover");
    assert!(!pts.is_empty());
    // C2 quintic fade at 65 deg between 0.7*78=54.6 and 78.0: t = 0.444 -> fade ~= 0.60.
    let max_over = pts.iter().map(|p| p.overburden).fold(0.0f32, f32::max);
    assert!(
        max_over > 0.03 && max_over < 0.06,
        "unexpected steep bank depth: {max_over}"
    );
}

fn particle(position: [f32; 3], damage: f32) -> ba_snow_gpu::SnowParticle {
    ba_snow_gpu::SnowParticle {
        position,
        fill: 1.0,
        velocity: [0.0; 3],
        material: 0,
        compaction: 0.0,
        damage,
        overburden: 0.0,
        reserved: 0,
    }
}

fn mesh_of(cell: f32, points: &[ba_snow_gpu::SnowParticle]) -> SnowMesh {
    let mut solver = SnowSolver::new(SnowConfig {
        cell,
        min: [-0.4; 3],
        max: [0.4; 3],
        ..Default::default()
    })
    .expect("solver");
    solver.add(points, false).expect("add snow");
    solver.mesh().expect("mesh snow")
}

/// Number of separate pieces in a mesh.
fn pieces(mesh: &SnowMesh) -> usize {
    let mut root: Vec<usize> = (0..mesh.positions.len()).collect();
    fn find(root: &mut [usize], mut i: usize) -> usize {
        while root[i] != i {
            root[i] = root[root[i]];
            i = root[i];
        }
        i
    }
    for t in mesh.indices.as_chunks::<3>().0 {
        for k in 1..3 {
            let (a, b) = (find(&mut root, t[0] as usize), find(&mut root, t[k] as usize));
            root[a] = b;
        }
    }
    (0..root.len()).filter(|&i| root[i] == i).count()
}

/// Breaking snow leaves crumbs. A lone grain can be smaller than the sampling
/// grid and slip through it, but about half of them have to show.
#[test]
fn loose_grains_of_broken_snow_stay_visible() {
    if !gpu() {
        return;
    }
    let cell = 0.02f32;
    let points: Vec<_> = (0..64)
        .map(|i| {
            let shift = 0.0037 * (i * 7 % 5) as f32;
            let at = [i % 4, (i / 4) % 4, i / 16];
            particle(at.map(|k| (k as f32 - 1.5) * 8.0 * cell + shift), 0.95)
        })
        .collect();
    let mesh = mesh_of(cell, &points);
    assert_closed_non_degenerate(&mesh, "crumbs");
    let shown = pieces(&mesh);
    assert!((24..=64).contains(&shown), "{shown} of 64 grains left a crumb");
}

/// The mesher evens out untouched snow, and only that: a torn face keeps the
/// pits and grains that catch the light.
#[test]
fn torn_faces_stay_rough_while_untouched_snow_is_smooth() {
    if !gpu() {
        return;
    }
    let (cell, pitch) = (0.02f32, 0.01f32);
    let slab = |damage: f32| {
        let mut points = Vec::new();
        for i in 0..24 * 24 * 8 {
            let c = [i % 24, (i / 24) % 24, i / 576];
            // The same shaken packing for both, so only the damage differs.
            let shake = |axis: usize| {
                let h = ((i * 3 + axis) as u32).wrapping_mul(2_654_435_761) >> 16;
                (h as f32 / 65_535.0 - 0.5) * 0.9 * pitch
            };
            points.push(particle(
                std::array::from_fn(|a| (c[a] as f32 - 11.5) * pitch + shake(a)),
                damage,
            ));
        }
        let mesh = mesh_of(cell, &points);
        assert_closed_non_degenerate(&mesh, "slab");
        // Mean tilt of the normals on the inner part of the top face.
        let tilts: Vec<f32> = mesh
            .positions
            .iter()
            .zip(&mesh.normals)
            .filter(|(p, n)| p[0].abs() < 0.07 && p[1].abs() < 0.07 && n[2] > 0.2)
            .map(|(_, n)| n[2].min(1.0).acos().to_degrees())
            .collect();
        tilts.iter().sum::<f32>() / tilts.len() as f32
    };
    let (whole, torn) = (slab(0.0), slab(0.9));
    assert!(torn > 1.5 * whole, "torn {torn:.1} deg, untouched {whole:.1} deg");
}

#[test]
fn thin_untouched_sheets_and_broken_clods_mesh_closed() {
    if !gpu() {
        return;
    }
    let (cell, pitch) = (0.02f32, 0.01f32);
    let block = |n: [i32; 3], damage: f32| {
        let mut points = Vec::new();
        for z in 0..n[2] {
            for y in -n[1]..n[1] {
                for x in -n[0]..n[0] {
                    points.push(particle([x, y, z].map(|v| (v as f32 + 0.5) * pitch), damage));
                }
            }
        }
        mesh_of(cell, &points)
    };
    // The one-cell rim of a feathered cover.
    let sheet = block([6, 6, 2], 0.0);
    assert_closed_non_degenerate(&sheet, "sheet");
    assert!(sheet.indices.len() >= 300, "{} indices", sheet.indices.len());
    let clod = block([3, 3, 6], 0.95);
    assert_closed_non_degenerate(&clod, "clod");
    assert_eq!(pieces(&clod), 1);
}

/// The midpoint of two opposing kernels has zero centroid offset even
/// when it lies outside both fragments. It must stay air after relaxation.
#[test]
fn failed_bonds_do_not_mesh_across_an_empty_sample() {
    if !gpu() {
        return;
    }
    let cell = 0.02;
    for center in [0.0, 0.08] {
        let points = [-0.6, 0.6].map(|s| particle([center + s * cell, 0.0, 0.0], 1.0));
        let broken = mesh_of(cell, &points);
        assert_closed_non_degenerate(&broken, "separated grains");
        assert_eq!(pieces(&broken), 2, "bridge at x={center}");
    }
}
