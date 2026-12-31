//! Property-based tests for continuous snow cover seeding, steep-slope fade,
//! and seamless terrain boundary skirt conformance.

use ba_ffi::BaSnowCover;
use ba_snow_gpu::{
    SnowMesh, apply_boundary_skirt,
    cover::{CoverConfig, Receiver, sample_cover, sample_cover_with_skirt},
};
use tear_pbt::prelude::*;

fn box_mesh(
    x0: f32,
    x1: f32,
    y0: f32,
    y1: f32,
    z0: f32,
    z1: f32,
) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let v = vec![
        [x0, y0, z0],
        [x1, y0, z0],
        [x1, y1, z0],
        [x0, y1, z0],
        [x0, y0, z1],
        [x1, y0, z1],
        [x1, y1, z1],
        [x0, y1, z1],
    ];
    let t = vec![
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [2, 3, 7],
        [2, 7, 6],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ];
    (v, t)
}

fn smootherstep_test(t: f32) -> f32 {
    let u = t.clamp(0.0, 1.0);
    u * u * u * (u * (u * 6.0 - 15.0) + 10.0)
}

#[test]
fn feather_parameter_boundaries_and_rim_taper() {
    use ba_snow_gpu::cover::cover_top;
    use std::collections::HashMap;

    assert_eq!(BaSnowCover::default().feather_m, 0.0);
    assert_eq!(CoverConfig::default().feather_m, 0.0);

    let (v, t) = sloped_plane(0.35, 20.0);
    let receivers = [Receiver {
        vertices: &v,
        triangles: &t,
        holds_snow: true,
    }];
    for bad in [f32::NAN, -0.01, f32::INFINITY] {
        let err = sample_cover(
            &receivers,
            &CoverConfig {
                min: [-0.25, -0.25],
                max: [0.25, 0.25],
                feather_m: bad,
                ..Default::default()
            },
            0.02,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("feather_m"), "unexpected error {err}");
    }

    let zero = CoverConfig {
        depth_m: 0.08,
        min: [-0.25, -0.25],
        max: [0.25, 0.25],
        undulation: 0.0,
        grain: 0.0,
        feather_m: 0.0,
        ..Default::default()
    };
    let direct = sample_cover(&receivers, &zero, 0.02).unwrap();
    let (skirted, skirt) = sample_cover_with_skirt(&receivers, &zero, 0.02).unwrap();
    assert!(skirt.is_none(), "zero feather must not emit a skirt");
    assert_eq!(direct, skirted);

    let half = 0.25f32;
    let spacing = 0.03f32;
    let depth = 0.09f32;
    property(
        (r#gen::f64_range(0.0..=35.0), r#gen::f64_range(0.04..=0.60)),
        |_cx, (angle_f64, feather_f64)| {
            let angle = angle_f64 as f32;
            let feather = feather_f64 as f32;
            let tan_a = angle.to_radians().tan();
            let rad = angle.to_radians();
            let exact_n = [-rad.sin(), 0.0, rad.cos()];
            let (v, t) = sloped_plane(0.35, angle);
            let receivers = [Receiver {
                vertices: &v,
                triangles: &t,
                holds_snow: true,
            }];
            let cfg = CoverConfig {
                depth_m: depth,
                min: [-half, -half],
                max: [half, half],
                undulation: 0.0,
                grain: 0.0,
                feather_m: feather,
                ..Default::default()
            };
            let (pts, skirt) = sample_cover_with_skirt(&receivers, &cfg, spacing).unwrap();
            let skirt = skirt.expect("feather > 0 must emit a skirt");
            assert_eq!(skirt.feather_m, feather);
            assert_eq!(skirt.min, [-half, -half]);
            assert_eq!(skirt.max, [half, half]);
            assert_eq!(skirt.spacing_m, spacing);
            assert!(skirt.cols > 0 && skirt.rows > 0);
            for (x, y) in [(0.0, 0.0), (0.17, -0.11), (-half + 0.02, 0.13)] {
                let (zg, ng) = skirt.sample(x, y).expect("skirt sample inside bounds");
                let expected_z = x * tan_a;
                assert!(
                    (zg - expected_z).abs() < 3e-4,
                    "angle {angle} feather {feather}: ground {zg} vs {expected_z}"
                );
                let dot =
                    (ng[0] * exact_n[0] + ng[1] * exact_n[1] + ng[2] * exact_n[2]).clamp(-1.0, 1.0);
                assert!(
                    dot.acos().to_degrees() < 0.2,
                    "angle {angle}: ground normal error {} deg",
                    dot.acos().to_degrees()
                );
            }
            let (outside_z, outside_n) = skirt
                .sample(half + 0.02, 0.05)
                .expect("skirt extrapolates outside bounds");
            assert!(
                (outside_z - (half + 0.02) * tan_a).abs() < 2e-3,
                "outside ground extrapolation {outside_z}"
            );
            assert!(outside_n[2] > 0.5);

            let top = cover_top(&receivers, &cfg, spacing).unwrap();
            let cols = top.cols;
            let rows = top.rows;
            let row = rows / 2;
            let mut heights = Vec::new();
            for cx in 0..cols {
                let x = top.min[0] + (cx as f32 + 0.5) * spacing;
                let z = top.heights[row * cols + cx];
                assert!(z.is_finite(), "bare column at x={x} feather={feather}");
                let ground = x * tan_a;
                let h = z - ground;
                heights.push(h);
            }
            let min_sheet = (2.0 * spacing).min(depth);
            for &h in &heights {
                assert!(
                    (min_sheet - 1e-4..=depth + 1e-4).contains(&h),
                    "angle {angle} feather {feather}: column thickness {h}"
                );
            }
            let x_center = top.min[0] + (cols / 2) as f32 * spacing + 0.5 * spacing;
            let dx_center = (x_center - cfg.min[0]).min(cfg.max[0] - x_center).max(0.0);
            let y_center = top.min[1] + (row as f32 + 0.5) * spacing;
            let dy_center = (y_center - cfg.min[1]).min(cfg.max[1] - y_center).max(0.0);
            let center =
                smootherstep_test(dx_center / feather) * smootherstep_test(dy_center / feather);
            let expected_center = min_sheet + (depth - min_sheet) * center;
            let mid = heights[cols / 2];
            assert!(
                mid <= expected_center + 2e-3
                    && mid >= min_sheet + 0.25 * (expected_center - min_sheet),
                "angle {angle} feather {feather}: center height {mid} vs {expected_center}"
            );
            for cx in 0..cols.saturating_sub(1) {
                let diff = (heights[cx + 1] - heights[cx]).abs();
                let max_slope_step = 1.9 * depth * spacing / feather.max(1e-6);
                assert!(
                    diff <= max_slope_step + 2e-3,
                    "angle {angle} feather {feather}: step seam {diff} > {max_slope_step}"
                );
                if cx < cols / 2 {
                    assert!(
                        heights[cx + 1] >= heights[cx] - 2e-3,
                        "angle {angle} feather {feather}: non-monotonic rise at {cx}"
                    );
                } else {
                    assert!(
                        heights[cx + 1] <= heights[cx] + 2e-3,
                        "angle {angle} feather {feather}: non-monotonic fall at {cx}"
                    );
                }
            }
            if feather > half {
                assert!(
                    mid < depth - 1e-3,
                    "feather {feather} > half-width {half} left a flat plateau at center: {mid}"
                );
            } else if dx_center >= feather + 2.0 * spacing && dy_center >= feather + 2.0 * spacing {
                assert!(
                    (mid - depth).abs() < 2e-3,
                    "angle {angle} feather {feather}: interior plateau {mid} vs {depth}"
                );
            }
            // Every emitted particle must stay inside the requested rectangle.
            let mut columns: HashMap<(i32, i32), u32> = HashMap::new();
            for p in &pts {
                assert!(p.position.iter().all(|v| v.is_finite()));
                let ix = ((p.position[0] - cfg.min[0]) / spacing - 0.5).round() as i32;
                let iy = ((p.position[1] - cfg.min[1]) / spacing - 0.5).round() as i32;
                assert!(ix >= 0 && ix < cols as i32 && iy >= 0 && iy < rows as i32);
                *columns.entry((ix, iy)).or_insert(0) += 1;
            }
            assert_eq!(columns.len(), cols * rows, "feathered rim left holes");
            for &count in columns.values() {
                assert!(count >= 2, "column collapsed to {count} particle layers");
            }
        },
    )
    .property_id("P-SNOW-SURF-3")
    .title("Feather boundaries, oversized feather overlap and monotonic rim taper stay continuous")
    .seed(0x5703)
    .runs(16)
    .check();
}

#[test]
fn boundary_skirt_rim_is_monotonic_and_seam_free() {
    let half = 0.25f32;
    let depth = 0.08f32;
    let cover_spacing = 0.02f32;
    let cell = 0.0125f32;
    let n = (2.0 * half / cell).round() as usize;
    property(
        (r#gen::f64_range(0.0..=35.0), r#gen::f64_range(0.05..=0.60)),
        |_cx, (angle_f64, feather_f64)| {
            let angle = angle_f64 as f32;
            let feather = feather_f64 as f32;
            let rad = angle.to_radians();
            let tan_a = rad.tan();
            let exact_n = [-rad.sin(), 0.0, rad.cos()];
            let (v, t) = sloped_plane(0.35, angle);
            let receivers = [Receiver {
                vertices: &v,
                triangles: &t,
                holds_snow: true,
            }];
            let cfg = CoverConfig {
                depth_m: depth,
                min: [-half, -half],
                max: [half, half],
                undulation: 0.0,
                grain: 0.0,
                feather_m: feather,
                ..Default::default()
            };
            let (_pts, skirt) = sample_cover_with_skirt(&receivers, &cfg, cover_spacing).unwrap();
            let skirt = skirt.expect("feather emits skirt");

            let mut mesh = SnowMesh::default();
            let side = n + 1;
            for j in 0..=n {
                for i in 0..=n {
                    let x = -half + i as f32 * cell;
                    let y = -half + j as f32 * cell;
                    let zg = x * tan_a;
                    mesh.positions.push([x, y, zg + depth]);
                    mesh.normals.push(exact_n);
                    mesh.surface.push([0.4, 0.2, 0.5, 0.1]);
                    mesh.stain.push([0.35, 0.02, 0.01, 0.8]);
                    mesh.glaze.push(0.5);
                }
            }
            for j in 0..n {
                for i in 0..n {
                    let a = (j * side + i) as u32;
                    let b = a + 1;
                    let c = a + side as u32;
                    let d = c + 1;
                    mesh.indices.extend([a, b, c, b, d, c]);
                }
            }
            apply_boundary_skirt(&mut mesh, &skirt, cell);

            for (k, p) in mesh.positions.iter().enumerate() {
                assert!(p.iter().all(|v| v.is_finite()), "vertex {k}: {p:?}");
                let zg = p[0] * tan_a;
                let h = p[2] - zg;
                assert!(
                    (-2e-4..=depth + 2e-4).contains(&h),
                    "angle {angle} feather {feather} vertex {k}: outside slab {h}"
                );
                let nrm = mesh.normals[k];
                assert!(nrm[2] > 0.0, "vertex {k} flipped normal {nrm:?}");
            }
            let row = n / 2;
            let rim_pad = (1.25 * cell).min(0.45 * feather);
            let span = (feather - rim_pad).max(1e-6);
            let max_step = 1.9 * depth * cell / span + 2e-4;
            let mut prev_h: Option<f32> = None;
            for i in 0..=n {
                let idx = row * side + i;
                let p = mesh.positions[idx];
                let zg = p[0] * tan_a;
                let h = p[2] - zg;
                if let Some(prev) = prev_h {
                    if i <= n / 2 {
                        assert!(
                            h >= prev - 2e-4,
                            "angle {angle} feather {feather}: rim height fell on approach {prev} -> {h}"
                        );
                    } else {
                        assert!(
                            h <= prev + 2e-4,
                            "angle {angle} feather {feather}: rim height rose on departure {prev} -> {h}"
                        );
                    }
                    assert!(
                        (h - prev).abs() <= max_step,
                        "angle {angle} feather {feather}: rim step seam {} > {max_step}",
                        (h - prev).abs()
                    );
                }
                if i > 0 {
                    let prev_idx = row * side + i - 1;
                    let dot = mesh.normals[prev_idx]
                        .iter()
                        .zip(mesh.normals[idx])
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                        .clamp(-1.0, 1.0);
                    assert!(
                        dot > 0.15,
                        "angle {angle} feather {feather}: normal flipped {} deg at {i}",
                        dot.acos().to_degrees()
                    );
                }
                prev_h = Some(h);
            }
            for &i in &[0usize, 1usize, n - 1, n] {
                let idx = row * side + i;
                let p = mesh.positions[idx];
                let zg = p[0] * tan_a;
                assert!(
                    (p[2] - zg).abs() < 2e-4,
                    "angle {angle} feather {feather}: rim not conformed at {i}: {}",
                    p[2] - zg
                );
                let dot = mesh.normals[idx]
                    .iter()
                    .zip(exact_n)
                    .map(|(a, b)| a * b)
                    .sum::<f32>()
                    .clamp(-1.0, 1.0);
                assert!(
                    dot.acos().to_degrees() < 0.5,
                    "angle {angle} feather {feather}: rim normal off by {} deg",
                    dot.acos().to_degrees()
                );
                assert_eq!(mesh.surface[idx][0], 0.0);
                assert_eq!(mesh.stain[idx][3], 0.0);
                assert_eq!(mesh.glaze[idx], 0.0);
            }
            let center_idx = (n / 2) * side + n / 2;
            let center_dx = half - 0.5 * cell;
            if center_dx >= feather + cell {
                assert_eq!(
                    mesh.positions[center_idx][2],
                    (mesh.positions[center_idx][0] * tan_a) + depth
                );
                assert_eq!(mesh.stain[center_idx][3], 0.8);
                assert_eq!(mesh.glaze[center_idx], 0.5);
            }
        },
    )
    .property_id("P-SNOW-SURF-4")
    .title("Feathered rim tapers monotonically with smooth normals and zero step seam")
    .seed(0x5704)
    .runs(16)
    .check();
}

#[test]
fn steep_cliff_and_overhang_reject_snow_with_feather() {
    let (gv, gt) = sloped_plane(1.2, 0.0);
    let (cv, ct) = box_mesh(-0.4, 0.0, -0.3, 0.3, 0.0, 0.5);
    let (ov, ot) = box_mesh(-0.05, 0.35, -0.3, 0.3, 0.42, 0.5);
    let receivers = [
        Receiver {
            vertices: &gv,
            triangles: &gt,
            holds_snow: true,
        },
        Receiver {
            vertices: &cv,
            triangles: &ct,
            holds_snow: true,
        },
        Receiver {
            vertices: &ov,
            triangles: &ot,
            holds_snow: true,
        },
    ];
    let half = 0.5f32;
    property(r#gen::f64_range(0.15..=0.70), |_cx, feather_f64| {
        let feather = feather_f64 as f32;
        let cfg = CoverConfig {
            depth_m: 0.06,
            min: [-half, -half],
            max: [half, half],
            max_slope_deg: 45.0,
            undulation: 0.0,
            grain: 0.0,
            feather_m: feather,
            ..Default::default()
        };
        let (pts, skirt) = sample_cover_with_skirt(&receivers, &cfg, 0.02).unwrap();
        let skirt = skirt.expect("feather emits skirt");
        assert!((skirt.feather_m - feather).abs() < 1e-6);
        assert!(!pts.is_empty());
        let mut top_snow = false;
        for p in &pts {
            let [x, y, z] = p.position;
            assert!(p.position.iter().all(|v| v.is_finite()));
            assert!(x >= cfg.min[0] - 1e-4 && x <= cfg.max[0] + 0.02 + 1e-4);
            assert!(y >= cfg.min[1] - 1e-4 && y <= cfg.max[1] + 0.02 + 1e-4);
            assert!(
                !(0.12 < z && z < 0.41),
                "snow on steep cliff or overhang underside: {p:?}, feather {feather}"
            );
            assert!(
                !(x > -0.06 && x < 0.06 && 0.12 < z && z < 0.48),
                "snow column on vertical cliff face: {p:?}"
            );
            if z > 0.45 {
                top_snow = true;
            }
        }
        assert!(top_snow, "horizontal cliff/overhang top stayed bare");
    })
    .property_id("P-SNOW-SURF-5")
    .title("Steep cliff faces and overhang undersides stay bare under feathered covers")
    .seed(0x5705)
    .runs(10)
    .check();
}

#[test]
fn snow_feather_paging_matches_resident_and_releases_scratch() {
    use std::sync::Arc;

    use ba_fluid_gpu::collider::ColliderShape;
    use ba_fluid_gpu::gpu_context::{GpuContext, gpu_available};
    use ba_snow_gpu::{
        Cover, SnowCollider, SnowConfig, SnowMaterial, SnowParticle, SnowSceneConfig, SnowSession,
        Surface,
    };

    if !gpu_available() {
        return;
    }
    fn canonical(mut pts: Vec<SnowParticle>) -> Vec<SnowParticle> {
        pts.sort_by(|a, b| {
            a.position[0]
                .to_bits()
                .cmp(&b.position[0].to_bits())
                .then_with(|| a.position[1].to_bits().cmp(&b.position[1].to_bits()))
                .then_with(|| a.position[2].to_bits().cmp(&b.position[2].to_bits()))
                .then_with(|| a.fill.to_bits().cmp(&b.fill.to_bits()))
                .then_with(|| a.compaction.to_bits().cmp(&b.compaction.to_bits()))
        });
        pts
    }
    fn watertight(indices: &[u32]) {
        let mut edges: std::collections::HashMap<(u32, u32), i32> =
            std::collections::HashMap::new();
        for t in indices.as_chunks::<3>().0 {
            for (i, j) in [(0, 1), (1, 2), (2, 0)] {
                *edges.entry((t[i], t[j])).or_insert(0) += 1;
                *edges.entry((t[j], t[i])).or_insert(0) -= 1;
            }
        }
        assert!(
            edges.values().all(|&n| n == 0),
            "feathered snow mesh has unpaired boundary half-edges"
        );
    }
    let ctx = GpuContext::acquire().unwrap();
    let weak = Arc::downgrade(&ctx);
    let surface = Surface {
        vertices: vec![
            [-0.35, -0.35, 0.0],
            [0.35, -0.35, 0.0],
            [0.35, 0.35, 0.0],
            [-0.35, 0.35, 0.0],
        ],
        triangles: vec![[0, 1, 2], [0, 2, 3]],
        holds_snow: true,
    };
    let cover = Cover {
        surfaces: vec![surface],
        config: CoverConfig {
            depth_m: 0.06,
            min: [-0.25, -0.25],
            max: [0.25, 0.25],
            undulation: 0.0,
            grain: 0.0,
            feather_m: 0.2,
            ..Default::default()
        },
    };
    let make = |tile_vram_target: u64| SnowSceneConfig {
        solver: SnowConfig {
            cell: 0.02,
            fps: 24.0,
            min: [-0.3, -0.3, -0.05],
            max: [0.3, 0.3, 0.2],
            colliders: vec![
                SnowCollider::new(
                    "ground",
                    ColliderShape::Plane {
                        normal: [0.0, 0.0, 1.0],
                        offset: 0.0,
                    },
                )
                .grip(0.5, 0.0),
            ],
            materials: vec![SnowMaterial::packed()],
            rest_frames: 2,
            tile_vram_target,
            ..Default::default()
        },
        covers: vec![cover.clone()],
        ..Default::default()
    };
    let mut resident = SnowSession::with_context(Arc::clone(&ctx), make(u64::MAX)).unwrap();
    let mut paged = SnowSession::with_context(ctx, make(1)).unwrap();
    for _ in 0..2 {
        resident.step().unwrap();
        paged.step().unwrap();
    }
    let rp = canonical(resident.solver().read_particles().unwrap());
    let pp = canonical(paged.solver().read_particles().unwrap());
    assert_eq!(pp, rp, "paged feathered cover diverged from resident");
    let rframe = resident.frame().unwrap();
    let pframe = paged.frame().unwrap();
    assert_eq!(pframe.mesh.positions.len(), rframe.mesh.positions.len());
    assert_eq!(pframe.mesh.indices.len(), rframe.mesh.indices.len());
    watertight(&pframe.mesh.indices);
    assert!(
        pframe
            .mesh
            .positions
            .iter()
            .flatten()
            .all(|v| v.is_finite()),
        "paged feathered mesh contains non-finite positions"
    );
    assert!(
        paged.solver().vram_stats().parked_tiles > 0,
        "tight snow VRAM target did not park sleeping tiles"
    );
    paged.release_scratch();
    let stats = paged.solver().vram_stats();
    assert_eq!(stats.mesh, 0);
    assert_eq!(stats.staging, 0);
    drop(resident);
    drop(paged);
    assert!(
        weak.upgrade().is_none(),
        "GpuContext must be released after dropping both snow sessions"
    );
}

struct LoweredSnow {
    graph: ba_data_abi::scene_graph::MaterialGraph,
    scene: ba_data_abi::scene_graph::Scene,
}

fn lower_snow_material(path: &std::path::Path, name: &str) -> LoweredSnow {
    let bytes = std::fs::read(path).expect("read saved blend");
    let blend = ba_data_abi::blend::Blend::parse(&bytes).expect("parse saved blend");
    let material = blend
        .materials()
        .find(|m| m.name == name)
        .unwrap_or_else(|| panic!("material {name} missing from saved blend"));
    let mut scene = ba_data_abi::scene_graph::Scene::default();
    let graph = ba_core::blend_bridge::material_graph(
        &blend,
        &material,
        &mut scene,
        std::path::Path::new("."),
    )
    .expect("lower material graph");
    LoweredSnow { graph, scene }
}

/// One surface state a snow look has to shade.
#[derive(Clone, Copy, Default, Debug)]
struct SnowState {
    /// Compaction, damage, wetness, exposure.
    state: [f32; 4],
    stain: [f32; 4],
    glaze: f32,
    grit: f32,
    distance: f32,
}

impl SnowState {
    fn all() -> Vec<Self> {
        let mut out = Vec::new();
        for state in [
            [0.0, 0.0, 0.05, 0.0],
            [0.02, 0.9, 0.05, 0.95],
            [0.5, 0.6, 0.05, 0.1],
            [0.2, 0.4, 0.45, 0.2],
            [0.1, 0.8, 0.95, 0.3],
        ] {
            for (stain, glaze, grit) in [
                ([0.0; 4], 0.0, 0.0),
                ([0.42, 0.02, 0.01, 0.7], 0.0, 0.0),
                ([0.0; 4], 0.8, 0.0),
                ([0.0; 4], 0.0, 0.6),
            ] {
                for distance in [1.0, 7.0, 60.0] {
                    out.push(Self { state, stain, glaze, grit, distance });
                }
            }
        }
        out
    }
}

/// What the snow body and its ice facets receive for `at`.
#[derive(Debug)]
struct Shaded {
    body: [[f32; 4]; 7],
    /// Share of the light the facets mirror.
    sparkle: f32,
    /// Bump strengths.
    relief: Vec<f32>,
    /// Share of sunlight let through to snow 0.1 m behind.
    through: f32,
}

impl LoweredSnow {
    fn shade(&self, at: SnowState) -> Shaded {
        use ba_data_abi::scene_graph::shader::probe::Ray;
        let seen = ba_data_abi::scene_graph::shader::probe::Probe {
            graph: &self.graph,
            attribute: &|name| match name {
                "snow_state" => Some(at.state),
                "snow_stain" => Some(at.stain),
                "snow_glaze" => Some([at.glaze; 4]),
                "snow_grit" => Some([at.grit; 4]),
                _ => None,
            },
            ramp: &|hash| self.scene.resources.bytes(*hash).map(<[u8]>::to_vec),
            position: [0.31, -0.12, 0.24],
            normal: [0.0, 0.0, 1.0],
            view_distance: at.distance,
            ray: Ray::Camera,
        };
        let probe = |ray| ba_data_abi::scene_graph::shader::probe::Probe { ray, ..seen };
        let only = |ty: &str| {
            let mut ids = self.graph.nodes.iter().filter(|(_, n)| n.ty == ty);
            let (&id, _) = ids.next().unwrap_or_else(|| panic!("no {ty}"));
            assert!(ids.next().is_none(), "more than one {ty}");
            id
        };
        let body = only("principled_bsdf");
        let source = |node: u32, inlet: &str| {
            let mut links = self.graph.links.iter();
            links.find(|l| l.dst == node && l.inlet == inlet).unwrap().src
        };
        let veil = source(0, "surface");
        let mut relief: Vec<f32> = self
            .graph
            .nodes
            .iter()
            .filter(|(_, n)| n.ty == "bump")
            .map(|(&id, _)| seen.input(id, "strength").unwrap()[0])
            .collect();
        relief.sort_by(f32::total_cmp);
        Shaded {
            body: [
                "base_color",
                "roughness",
                "coat",
                "coat_roughness",
                "subsurface_weight",
                "subsurface_scale",
                "subsurface_radius",
            ]
            .map(|inlet| seen.input(body, inlet).unwrap_or_else(|| panic!("no {inlet}"))),
            sparkle: seen.input(source(veil, "closure1"), "fac").unwrap()[0],
            through: probe(Ray::Shadow(0.1)).input(veil, "fac").unwrap()[0],
            relief,
        }
    }

    /// Holds for every tuning of the look.
    fn assert_sound(&self) {
        self.graph.encode().expect("graph encodes");
        for at in SnowState::all() {
            let s = self.shade(at);
            assert!(s.body.iter().flatten().all(|v| v.is_finite() && *v >= 0.0), "{at:?} {s:?}");
            assert!(s.relief.iter().all(|r| (0.0..=1.0).contains(r)), "{at:?} {s:?}");
            assert!((0.0..=1.0).contains(&s.sparkle), "{at:?} {s:?}");
            assert!((0.0..1.0).contains(&s.through), "{at:?} {s:?}");
        }
    }
}

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() <= 2e-3 * a.abs().max(b.abs()).max(0.1)
}

#[test]
fn snow_look_is_shared_and_glows_down_to_the_smallest_crumb() {
    use ba_core::dom::NativeEngine;
    use ba_ffi::{BaStatus, ba_scene_snow_look, with_engine_scene};

    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("default_snow_look.blend");
    let mut engine = NativeEngine::new().unwrap();
    engine.file_reset(64, 64, 1, 24).unwrap();
    let mut first = u32::MAX;
    let mut second = u32::MAX;
    with_engine_scene(&mut engine, |scene| {
        assert_eq!(
            unsafe { ba_scene_snow_look(scene, &mut first) },
            BaStatus::Ok
        );
        assert_eq!(
            unsafe { ba_scene_snow_look(scene, &mut second) },
            BaStatus::Ok
        );
    });
    assert_eq!(first, second, "built-in Snow.Look must be shared");
    engine.file_save(&path, false, false).unwrap();

    let look = lower_snow_material(&path, "Snow.Look");
    look.assert_sound();
    let shade = |state| look.shade(SnowState { state, distance: 1.0, ..Default::default() });
    let [fresh, crumb, pressed] =
        [[0.0, 0.0, 0.05, 0.0], [0.0, 0.9, 0.05, 0.95], [0.5, 0.0, 0.05, 0.0]].map(shade);
    // The smallest crumb glows like the bank it broke from.
    assert_eq!(fresh.body, crumb.body);
    assert_eq!(fresh.body[4][0], 1.0);
    assert!(crumb.relief.iter().sum::<f32>() > fresh.relief.iter().sum::<f32>() + 0.6);
    // Pressed snow is glossier, bluer and lets less light through.
    assert!(fresh.body[1][0] - pressed.body[1][0] > 0.35);
    assert!(pressed.body[5][0] < 0.2 * fresh.body[5][0]);
    assert!(pressed.body[0][2] - pressed.body[0][0] > 0.15);
}

#[test]
fn snow_cover_feather_blood_builder() {
    let tmp = tempfile::tempdir().unwrap();
    let blend = tmp.path().join("snow_cover_feather.blend");
    let source = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let ground_a = s.box("GroundA", 0.8, 0.8, 0.1)?.at(-1.0, 0.0, -0.05)?
    let ground_b = s.box("GroundB", 0.8, 0.8, 0.1)?.at(1.0, 0.0, -0.05)?
    let _ = s.snow(baku.Snow {
        cell: 0.04,
        fps: 24.0,
        min: [-1.6, -0.6, -0.1],
        max: [1.6, 0.6, 0.5],
        last_frame: 1u32,
        solids: [baku.SnowSolid.mesh(ground_a), baku.SnowSolid.mesh(ground_b)],
        covers: [
            baku.SnowCover.on([ground_a], 0.05).within([-1.25, -0.25], [-0.75, 0.25]).feather(0.0),
            baku.SnowCover.on([ground_b], 0.05).within([0.75, -0.25], [1.25, 0.25]).feather(0.4),
        ],
    })?
    s.lint()?
}
"#;
    let Some((output, blend)) =
        run_snow_blood_script(tmp.path(), "snow_cover_feather.blood", source, &blend)
    else {
        return;
    };
    assert!(
        output.status.success(),
        "SnowCoverSpec.feather Blood script failed ({})\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let default = lower_snow_material(&blend, "Snow.Look");
    default.assert_sound();
}

#[test]
fn snow_look_options_match_the_built_in_look_and_scale_it() {
    let tmp = tempfile::tempdir().unwrap();
    let custom_blend = tmp.path().join("custom_snow_look.blend");
    let source = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let shared = s.snow_look()?
    let tuned = s.snow_look_ex(baku.SnowLookOptions {
        name: "SnowLookTuned",
        tint: [0.25, 0.5, 0.75],
        grain: 2.0,
        grain_scale: 2.5,
        sparkle: 0.05,
        sparkle_intensity: 2.0,
        roughness_scale: 0.5,
        sss_scale: 0.25,
    })?
    let plain = s.snow_look_ex(baku.SnowLookOptions { name: "SnowLookPlain" })?
    let clamped = s.snow_look_ex(baku.SnowLookOptions {
        name: "SnowLookClamped",
        grain: -1.0,
        grain_scale: 0.0,
        sparkle: 2.0,
        sparkle_intensity: -2.0,
        roughness_scale: -1.0,
        sss_scale: -0.5,
    })?
    assert tuned.id != shared.id
    assert clamped.id != shared.id
    assert tuned.id != clamped.id
    let _ = s.sphere("SharedSphere", 0.3, 8)?.at(-0.8, 0.0, 0.3)?.mat(shared)?
    let _ = s.sphere("PlainSphere", 0.3, 8)?.at(-1.6, 0.0, 0.3)?.mat(plain)?
    let _ = s.sphere("TunedSphere", 0.3, 8)?.at(0.0, 0.0, 0.3)?.mat(tuned)?
    let _ = s.sphere("ClampedSphere", 0.3, 8)?.at(0.8, 0.0, 0.3)?.mat(clamped)?
    s.lint()?
}
"#;
    let Some((output, custom_blend)) =
        run_snow_blood_script(tmp.path(), "snow_look_ex.blood", source, &custom_blend)
    else {
        return;
    };
    assert!(
        output.status.success(),
        "snow_look_ex Blood script failed ({})\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let [shared, plain, tuned, clamped] =
        ["Snow.Look", "SnowLookPlain", "SnowLookTuned", "SnowLookClamped"]
            .map(|name| lower_snow_material(&custom_blend, name));
    for look in [&shared, &plain, &tuned, &clamped] {
        look.assert_sound();
    }
    // The Blood copy with default options is the built-in look.
    for at in SnowState::all() {
        let (a, b) = (shared.shade(at), plain.shade(at));
        for (x, y) in a.body.iter().flatten().zip(b.body.iter().flatten()) {
            assert!(close(*x, *y), "{at:?}\n{a:?}\n{b:?}");
        }
        assert!(close(a.sparkle, b.sparkle), "{at:?}\n{a:?}\n{b:?}");
        assert!(close(a.through, b.through), "{at:?}\n{a:?}\n{b:?}");
        assert_eq!(a.relief.len(), b.relief.len());
        assert!(a.relief.iter().zip(&b.relief).all(|(x, y)| close(*x, *y)), "{at:?}\n{a:?}\n{b:?}");
    }
    let dry = SnowState { state: [0.0, 0.5, 0.0, 0.0], distance: 1.0, ..Default::default() };
    let [base, tuned, clamped] = [plain, tuned, clamped].map(|look| look.shade(dry));
    for (k, tint) in [0.25, 0.5, 0.75].into_iter().enumerate() {
        assert!(close(tuned.body[0][k], tint * base.body[0][k]));
    }
    assert!(close(tuned.body[1][0], 0.5 * base.body[1][0]));
    assert!(close(tuned.body[5][0], 0.25 * base.body[5][0]));
    assert!(tuned.relief.iter().sum::<f32>() > base.relief.iter().sum::<f32>());
    assert_eq!(clamped.body[5][0], 0.0);
    assert_eq!(clamped.sparkle, 0.0);
}

fn run_snow_blood_script(
    dir: &std::path::Path,
    script_name: &str,
    source: &str,
    blend: &std::path::Path,
) -> Option<(std::process::Output, std::path::PathBuf)> {
    let (ba_bin, daemon_bin, blood_bin, sdk) = snow_blood_bins()?;
    let script = dir.join(script_name);
    std::fs::write(&script, source).unwrap();
    let rt = dir.join("runtime");
    let cfg = dir.join("config");
    let state = dir.join("state");
    std::fs::create_dir_all(&rt).unwrap();
    std::fs::create_dir_all(&cfg).unwrap();
    std::fs::create_dir_all(&state).unwrap();
    let blood_dir = blood_bin.parent().unwrap();
    let path_env = format!(
        "{}:{}",
        blood_dir.display(),
        std::env::var("PATH").unwrap_or_default()
    );
    let output = std::process::Command::new(&ba_bin)
        .arg("--runtime-dir")
        .arg(&rt)
        .arg("run")
        .arg(&script)
        .arg("--no-qa")
        .arg("--save")
        .arg(blend)
        .env("PATH", &path_env)
        .env("BLOOD", &blood_bin)
        .env("BA_BLOOD_BIN", &blood_bin)
        .env("BAKU_BLOOD_SDK", &sdk)
        .env("BAKU_RUNTIME_DIR", &rt)
        .env("BAKU_STATE_DIR", &state)
        .env("XDG_CONFIG_HOME", &cfg)
        .env("BAKU_DAEMON_BIN", &daemon_bin)
        .env("BAKU_GPU", "0")
        .env_remove("BAKU_TOKEN")
        .env_remove("BAKU_SESSION")
        .env_remove("BAKU_CONFIG")
        .env_remove("BA_EXTENSIONS_DIR")
        .env_remove("BAKU_EXTENSIONS")
        .env_remove("BAKU_SESSION_EXTENSIONS")
        .stdin(std::process::Stdio::null())
        .output()
        .expect("spawn ba run for snow Blood script");
    Some((output, blend.to_path_buf()))
}

fn snow_blood_bins() -> Option<(
    std::path::PathBuf,
    std::path::PathBuf,
    std::path::PathBuf,
    std::path::PathBuf,
)> {
    use std::path::{Path, PathBuf};

    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("tear lives under repo root")
        .to_path_buf();
    let bin_dir = std::env::var_os("BA_TEAR_BIN_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            let mut dirs = Vec::new();
            if let Some(td) = std::env::var_os("CARGO_TARGET_DIR").filter(|v| !v.is_empty()) {
                dirs.push(PathBuf::from(td).join("blood-host/bin"));
            }
            dirs.push(root.join("target/blood-host/bin"));
            dirs.push(root.join("dist/blood-host/bin"));
            dirs.into_iter()
                .find(|d| d.join(format!("ba{}", std::env::consts::EXE_SUFFIX)).is_file())
        })
        .unwrap_or_else(|| root.join("target/blood-host/bin"));
    let ba_bin = std::env::var_os("RUST_BA")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| bin_dir.join("ba"));
    let daemon_bin = std::env::var_os("RUST_DAEMON")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| bin_dir.join("ba-daemon"));
    let sdk = root.join("bindings/blood");
    let blood_bin = std::env::var_os("BLOOD_BIN")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .or_else(|| {
            std::env::var_os("HOME")
                .filter(|v| !v.is_empty())
                .map(|h| PathBuf::from(h).join(".local/share/blood-0.0.28/blood"))
                .filter(|p| p.is_file())
        })
        .or_else(|| {
            std::env::var_os("PATH").and_then(|p| {
                std::env::split_paths(&p)
                    .map(|d| d.join("blood"))
                    .find(|c| c.is_file())
            })
        })?;
    if ba_bin.is_file() && daemon_bin.is_file() && sdk.is_dir() {
        Some((ba_bin, daemon_bin, blood_bin, sdk))
    } else {
        None
    }
}

fn sloped_plane(half: f32, angle_deg: f32) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let t = angle_deg.to_radians().tan();
    (
        vec![
            [-half, -half, -half * t],
            [half, -half, half * t],
            [half, half, half * t],
            [-half, half, -half * t],
        ],
        vec![[0, 1, 2], [0, 2, 3]],
    )
}

#[test]
fn top_anchored_seeding_is_continuous_and_mass_exact() {
    let (v, t) = sloped_plane(0.5, 0.0);
    let spacing = 0.01f32;
    property(r#gen::f64_range(0.025..=0.12), |_cx, depth_f64| {
        let depth = depth_f64 as f32;
        let receivers = [Receiver {
            vertices: &v,
            triangles: &t,
            holds_snow: true,
        }];
        let cfg = CoverConfig {
            depth_m: depth,
            min: [-0.25, -0.25],
            max: [0.25, 0.25],
            undulation: 0.0,
            ..Default::default()
        };
        let pts = sample_cover(&receivers, &cfg, spacing).expect("sample_cover");
        // Inspect the single interior column centered at (0.005, 0.005).
        let mut col_fill = 0.0f64;
        let mut top_z = f32::NEG_INFINITY;
        let mut top_fill = 0.0f32;
        for p in &pts {
            if (p.position[0] - 0.005).abs() < 0.0049 && (p.position[1] - 0.005).abs() < 0.0049 {
                col_fill += f64::from(p.fill);
                if p.position[2] > top_z {
                    top_z = p.position[2];
                    top_fill = p.fill;
                }
            }
        }
        let expected_top_z = depth - 0.5 * spacing;
        prop_assert!((top_z - expected_top_z).abs() < 1e-5);
        prop_assert!((top_fill - 1.0).abs() < 1e-6);
        let col_h = col_fill * f64::from(spacing);
        prop_assert!((col_h - f64::from(depth)).abs() < 1e-5);
    })
    .property_id("P-SNOW-SURF-1")
    .title("Top-anchored cover seeding keeps exact mass and continuous top layer across integer depth/spacing crossings")
    .seed(0x5701)
    .runs(64)
    .check();
}

#[test]
fn boundary_skirt_matches_sloped_ground_and_tucks_underside() {
    assert_eq!(std::mem::size_of::<BaSnowCover>(), 88);
    assert_eq!(std::mem::offset_of!(BaSnowCover, feather_m), 76);
    assert_eq!(std::mem::offset_of!(BaSnowCover, holds), 80);

    let cell = 0.014f32;
    let spacing = cell * 0.5;
    let half = 0.30f32;
    property(
        (r#gen::f64_range(0.0..=35.0), r#gen::f64_range(0.05..=0.18)),
        |_cx, (angle_f64, feather_f64)| {
            let angle = angle_f64 as f32;
            let feather = feather_f64 as f32;
            let rad = angle.to_radians();
            let tan_a = rad.tan();
            let exact_n = [-rad.sin(), 0.0, rad.cos()];
            let (v, t) = sloped_plane(0.6, angle);
            let receivers = [Receiver {
                vertices: &v,
                triangles: &t,
                holds_snow: true,
            }];
            let cfg = CoverConfig {
                depth_m: 0.08,
                min: [-half, -half],
                max: [half, half],
                undulation: 0.0,
                feather_m: feather,
                ..Default::default()
            };
            let (_pts, skirt) =
                sample_cover_with_skirt(&receivers, &cfg, spacing).expect("cover with skirt");
            let skirt = skirt.expect("skirt emitted when feather_m > 0");

            // Probe outer-rim (including slightly inflated outside point),
            // side-wall, underside, and untouched interior vertices.
            let probe_xy = [
                (-half, 0.0),
                (half + 0.004, 0.12),
                (0.0, -half),
                (half, half),
                (0.0, 0.0),
            ];
            let mut mesh = SnowMesh::default();
            for &(x, y) in &probe_xy {
                let zg = x * tan_a;
                // Upward-facing top vertex
                mesh.positions.push([x, y, zg + 0.08]);
                mesh.normals.push([0.3, -0.2, 0.9327]);
                mesh.surface.push([0.4, 0.2, 0.5, 0.1]);
                mesh.stain.push([0.35, 0.02, 0.01, 0.8]);
                mesh.glaze.push(0.5);
                // Side-wall vertex above ground
                mesh.positions.push([x, y, zg + 0.02]);
                mesh.normals.push([1.0, 0.0, 0.0]);
                mesh.surface.push([0.0; 4]);
                mesh.stain.push([0.0; 4]);
                mesh.glaze.push(0.0);
                // Underside vertex
                mesh.positions.push([x, y, zg - 0.002]);
                mesh.normals.push([0.0, 0.0, -1.0]);
                mesh.surface.push([0.0; 4]);
                mesh.stain.push([0.0; 4]);
                mesh.glaze.push(0.0);
            }
            apply_boundary_skirt(&mut mesh, &skirt, cell);

            for (k, &(x, _y)) in probe_xy.iter().enumerate() {
                let zg = x * tan_a;
                let top_i = 3 * k;
                let side_i = 3 * k + 1;
                let bot_i = 3 * k + 2;
                if k < 4 {
                    // Outer rim: exact ground height & normal, faded attributes.
                    prop_assert!((mesh.positions[top_i][2] - zg).abs() < 1e-4);
                    let n = mesh.normals[top_i];
                    let dot = (n[0] * exact_n[0] + n[1] * exact_n[1] + n[2] * exact_n[2])
                        .clamp(-1.0, 1.0);
                    prop_assert!(dot.acos().to_degrees() < 0.2);
                    prop_assert!(mesh.stain[top_i][3] == 0.0);
                    prop_assert!(mesh.glaze[top_i] == 0.0);
                    // Side-wall and underside tucked strictly below ground.
                    prop_assert!(mesh.positions[side_i][2] < zg);
                    prop_assert!(mesh.positions[bot_i][2] < zg);
                } else {
                    // Interior untouched.
                    prop_assert!((mesh.positions[top_i][2] - (zg + 0.08)).abs() < 1e-6);
                    prop_assert!((mesh.stain[top_i][3] - 0.8).abs() < 1e-6);
                }
            }
        },
    )
    .property_id("P-SNOW-SURF-2")
    .title("Boundary skirt matches sloped ground height and normal on the outer rim and tucks underside below terrain")
    .seed(0x5702)
    .runs(48)
    .check();
}
