//! Property-based tests for continuous snow cover seeding, steep-slope fade,
//! and seamless terrain boundary skirt conformance.

use ba_ffi::BaSnowCover;
use ba_snow_gpu::{
    SnowMesh, apply_boundary_skirt,
    cover::{CoverConfig, Receiver, sample_cover, sample_cover_with_skirt},
};
use tear_pbt::prelude::*;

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
