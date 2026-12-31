//! P-BAKE: seeded analytic GPU properties of ba-bake-gpu.
//!
//! Each property builds a tiny analytic mesh whose expected baked values are known in
//! closed form. It acquires a real wgpu adapter through `bake`; without one the property
//! skips rather than failing on a headless machine.

use ba_core::engine_abi::gpu_hook::bake::{Corner, Format, Map, Settings, Triangle, bake};
use ba_snow_gpu::SnowMesh;
use ba_snow_gpu::bake_maps::{
    BakedSnowMaps, SnowBakeParams, SnowNormalSpace, SnowProjection, UvTargetTri, bake_maps,
};
use glam::{EulerRot, Mat3, Quat, Vec3};
use tear_pbt::prelude::*;

fn corner(position: Vec3, normal: Vec3, uv: [f32; 2]) -> Corner {
    Corner {
        position: position.to_array(),
        normal: normal.normalize().to_array(),
        uv,
        color: [0.5; 3],
    }
}

/// A planar quad with outward normal `a x b` (where `a` and `b` are half-extents).
fn quad(
    center: Vec3,
    a: Vec3,
    b: Vec3,
    normal: Vec3,
    uv_min: [f32; 2],
    uv_max: [f32; 2],
) -> [Triangle; 2] {
    let positions = [
        center - a - b,
        center + a - b,
        center + a + b,
        center - a + b,
    ];
    let uvs = [
        [uv_min[0], uv_min[1]],
        [uv_max[0], uv_min[1]],
        [uv_max[0], uv_max[1]],
        [uv_min[0], uv_max[1]],
    ];
    let corners: [Corner; 4] = std::array::from_fn(|i| corner(positions[i], normal, uvs[i]));
    [
        Triangle {
            corners: [corners[0], corners[1], corners[2]],
            material: 0,
        },
        Triangle {
            corners: [corners[0], corners[2], corners[3]],
            material: 0,
        },
    ]
}

/// Horizontal plane z=`z` covering x,y in [-half, half], with the given UV rectangle.
fn plane(z: f32, half: f32, uv_min: [f32; 2], uv_max: [f32; 2]) -> Vec<Triangle> {
    quad(
        Vec3::new(0., 0., z),
        Vec3::new(half, 0., 0.),
        Vec3::new(0., half, 0.),
        Vec3::Z,
        uv_min,
        uv_max,
    )
    .to_vec()
}

struct BoxFace {
    normal: Vec3,
    uv_min: [f32; 2],
    uv_max: [f32; 2],
}

/// Closed unit cube centred at the origin, each face in its own non-overlapping UV cell.
fn closed_box() -> (Vec<Triangle>, Vec<BoxFace>) {
    let specs = [
        (Vec3::X, Vec3::Y, Vec3::Z),
        (Vec3::NEG_X, Vec3::NEG_Y, Vec3::Z),
        (Vec3::Y, Vec3::NEG_X, Vec3::Z),
        (Vec3::NEG_Y, Vec3::X, Vec3::Z),
        (Vec3::Z, Vec3::X, Vec3::Y),
        (Vec3::NEG_Z, Vec3::X, Vec3::NEG_Y),
    ];
    let mut mesh = Vec::new();
    let mut faces = Vec::new();
    for (i, (normal, axis_a, axis_b)) in specs.into_iter().enumerate() {
        let col = (i % 3) as f32;
        let row = (i / 3) as f32;
        let uv_min = [col / 3., row / 2.];
        let uv_max = [(col + 1.) / 3., (row + 1.) / 2.];
        mesh.extend(quad(
            normal * 0.5,
            axis_a * 0.5,
            axis_b * 0.5,
            normal,
            uv_min,
            uv_max,
        ));
        faces.push(BoxFace {
            normal,
            uv_min,
            uv_max,
        });
    }
    (mesh, faces)
}

/// Rigidly rotate positions and normals (inverse transpose of a rotation is the rotation).
fn rotate(mesh: &[Triangle], rotation: Quat) -> Vec<Triangle> {
    let r = Mat3::from_quat(rotation);
    mesh.iter()
        .map(|triangle| {
            let corners: [Corner; 3] = std::array::from_fn(|i| {
                let c = triangle.corners[i];
                corner(
                    r * Vec3::from_array(c.position),
                    r * Vec3::from_array(c.normal),
                    c.uv,
                )
            });
            Triangle {
                corners,
                material: triangle.material,
            }
        })
        .collect()
}

/// Pixel containing a UV point, with row 0 at the top (Blender V up in the mesh data).
fn uv_pixel(uv: [f32; 2], res: u32) -> (u32, u32) {
    let x = (uv[0] * res as f32).floor().clamp(0., (res - 1) as f32) as u32;
    let y = ((1. - uv[1]) * res as f32)
        .floor()
        .clamp(0., (res - 1) as f32) as u32;
    (x, y)
}

/// True when a failure is just the absence of a wgpu adapter on a headless runner.
fn no_adapter(error: &anyhow::Error) -> bool {
    if error
        .downcast_ref::<ba_core::engine_abi::gpu_hook::GpuUnavailable>()
        .is_some()
    {
        return true;
    }
    let text = format!("{error:#}").to_ascii_lowercase();
    text.contains("no adapter")
        || text.contains("no gpu adapter")
        || text.contains("no wgpu adapter")
        || text.contains("compatible wgpu adapter")
        || text.contains("no suitable")
        || text.contains("adapters found")
        || text.contains("request_adapter")
}

/// Run a bake, skipping the property only when no GPU adapter exists.
fn try_bake(
    low: &[Triangle],
    high: Option<&[Triangle]>,
    cage: Option<&[Triangle]>,
    settings: &Settings,
) -> Option<ba_core::engine_abi::gpu_hook::bake::Bake> {
    match bake(low, high, cage, settings) {
        Ok(bake) => Some(bake),
        Err(error) if no_adapter(&error) => None,
        Err(error) => panic!("bake failed: {error:#}"),
    }
}

#[tear_pbt::test(profile = "pr")]
fn closed_box_coverage_and_normals() {
    let (mesh, faces) = closed_box();
    let mut skipped = false;
    property(r#gen::u32_range(8..=24).map(|n| n * 2), |_, res| {
        let settings = Settings {
            resolution: res,
            maps: vec![Map::Normal, Map::ObjectNormal, Map::Curvature],
            margin_px: 0,
            ..Settings::default()
        };
        settings.validate().unwrap();
        let Some(bake) = try_bake(&mesh, None, None, &settings) else {
            skipped = true;
            return;
        };
        prop_assert_eq!(
            bake.metrics.covered,
            res * res,
            "closed box covers every texel"
        );
        for y in 0..res {
            for x in 0..res {
                let normal = bake
                    .pixel(Map::Normal, x, y)
                    .expect("closed box covers the surface");
                for (i, channel) in normal.iter().enumerate() {
                    let expected = if i == 2 { 1. } else { 0.5 };
                    prop_assert!(
                        (channel - expected).abs() < 0.02,
                        "flat tangent normal at ({x},{y}): {normal:?}"
                    );
                }
                let object = bake
                    .pixel(Map::ObjectNormal, x, y)
                    .expect("closed box covers the surface");
                let decoded = [
                    object[0] * 2. - 1.,
                    object[1] * 2. - 1.,
                    object[2] * 2. - 1.,
                ];
                let norm = decoded.iter().map(|v| v * v).sum::<f32>().sqrt();
                let axis = decoded.iter().map(|v| v.abs()).fold(0., f32::max);
                prop_assert!((norm - 1.).abs() < 0.02, "unit object normal: {decoded:?}");
                prop_assert!(axis > 0.98, "face normal is an axis: {decoded:?}");
                prop_assert!(
                    decoded.iter().filter(|v| v.abs() > 0.02).count() == 1,
                    "one dominant face axis: {decoded:?}"
                );
            }
        }
        for face in &faces {
            let (x, y) = uv_pixel(
                [
                    0.5 * (face.uv_min[0] + face.uv_max[0]),
                    0.5 * (face.uv_min[1] + face.uv_max[1]),
                ],
                res,
            );
            prop_assert!(
                bake.pixel(Map::Curvature, x, y).unwrap()[0] > 0.5,
                "flat-shaded cube has convex edges"
            );
            let object = bake
                .pixel(Map::ObjectNormal, x, y)
                .expect("face centre covered");
            for (i, (channel, normal)) in object.iter().zip(face.normal.to_array()).enumerate() {
                let expected = 0.5 + 0.5 * normal;
                prop_assert!(
                    (channel - expected).abs() < 0.01,
                    "face {:?} channel {i}: got {object:?}, expected {expected}",
                    face.normal
                );
            }
        }
    })
    .property_id("P-BAKE-1")
    .title("Closed box covers its tile with flat tangent and outward object normals")
    .seed(0x0BA4_E001)
    .runs(8)
    .check();
    if skipped {
        eprintln!("[P-BAKE-1] no wgpu adapter; skipping the real-GPU property");
    }
}

#[tear_pbt::test(profile = "pr")]
fn margin_padding_is_exact() {
    let plane_mesh = plane(0., 0.5, [0.3, 0.3], [0.7, 0.7]);
    let mut skipped = false;
    property(
        r#gen::tuple((
            r#gen::u32_range(14..=24).map(|n| n * 2),
            r#gen::u32_range(1..=6),
        )),
        |_, (res, margin)| {
            let unpadded = Settings {
                resolution: res,
                maps: vec![Map::Normal],
                margin_px: 0,
                aa: 1,
                ..Settings::default()
            };
            let padded = Settings {
                margin_px: margin,
                ..unpadded.clone()
            };
            let Some(base) = try_bake(&plane_mesh, Some(&plane_mesh), None, &unpadded) else {
                skipped = true;
                return;
            };
            let Some(with_margin) = try_bake(&plane_mesh, Some(&plane_mesh), None, &padded) else {
                skipped = true;
                return;
            };
            let n = (res * res) as usize;
            let mut covered = vec![false; n];
            for y in 0..res {
                for x in 0..res {
                    covered[(y * res + x) as usize] = base.pixel(Map::Normal, x, y).is_some();
                }
            }
            let base_count = covered.iter().filter(|&&c| c).count();
            prop_assert!(base_count > 0, "island has covered texels");
            prop_assert!(base_count < n, "island leaves uncovered texels around it");
            prop_assert!(
                with_margin.pixel(Map::Normal, 0, 0).is_none(),
                "corner stays uncovered beyond the margin"
            );
            prop_assert!(
                with_margin.pixel(Map::Normal, res - 1, res - 1).is_none(),
                "opposite corner stays uncovered beyond the margin"
            );
            let limit = margin * margin;
            for y in 0..res {
                for x in 0..res {
                    let mut closest_euclid = u32::MAX;
                    for by in 0..res {
                        for bx in 0..res {
                            if !covered[(by * res + bx) as usize] {
                                continue;
                            }
                            let dx = x.abs_diff(bx);
                            let dy = y.abs_diff(by);
                            closest_euclid = closest_euclid.min(dx * dx + dy * dy);
                        }
                    }
                    let padded_pixel = with_margin.pixel(Map::Normal, x, y);
                    if closest_euclid <= limit {
                        prop_assert!(
                            padded_pixel.is_some(),
                            "texel ({x},{y}) within margin {margin} must be padded"
                        );
                    }
                    if padded_pixel.is_some() {
                        prop_assert!(
                            closest_euclid <= limit,
                            "texel ({x},{y}) is padded farther than margin {margin}"
                        );
                    }
                    if covered[(y * res + x) as usize] {
                        prop_assert!(
                            padded_pixel.is_some(),
                            "covered texel ({x},{y}) survives padding"
                        );
                    }
                }
            }
        },
    )
    .property_id("P-BAKE-2")
    .title("Margin fills exactly the covered island and its requested px band")
    .seed(0x0BA4_E002)
    .runs(8)
    .check();
    if skipped {
        eprintln!("[P-BAKE-2] no wgpu adapter; skipping the real-GPU property");
    }
}

#[tear_pbt::test(profile = "pr")]
fn rotated_normals_follow_object_space() {
    let (mesh, faces) = closed_box();
    let mut skipped = false;
    property(
        r#gen::tuple((
            r#gen::f64_range(-std::f64::consts::PI..=std::f64::consts::PI),
            r#gen::f64_range(-std::f64::consts::PI..=std::f64::consts::PI),
            r#gen::f64_range(-std::f64::consts::PI..=std::f64::consts::PI),
            r#gen::u32_range(6..=12).map(|n| n * 2),
        )),
        |_, (yaw, pitch, roll, res)| {
            let rotation = Quat::from_euler(EulerRot::XYZ, yaw as f32, pitch as f32, roll as f32);
            let rotated = rotate(&mesh, rotation);
            let r = Mat3::from_quat(rotation);
            let settings = Settings {
                resolution: res,
                maps: vec![Map::Normal, Map::ObjectNormal],
                margin_px: 0,
                ..Settings::default()
            };
            let Some(bake) = try_bake(&rotated, None, None, &settings) else {
                skipped = true;
                return;
            };
            prop_assert_eq!(bake.metrics.covered, res * res);
            for y in 0..res {
                for x in 0..res {
                    let tangent = bake.pixel(Map::Normal, x, y).expect("rotated box covered");
                    for (i, channel) in tangent.iter().enumerate() {
                        let expected = if i == 2 { 1. } else { 0.5 };
                        prop_assert!(
                            (channel - expected).abs() < 0.03,
                            "tangent space is rotation invariant at ({x},{y}): {tangent:?}"
                        );
                    }
                }
            }
            for face in &faces {
                let (x, y) = uv_pixel(
                    [
                        0.5 * (face.uv_min[0] + face.uv_max[0]),
                        0.5 * (face.uv_min[1] + face.uv_max[1]),
                    ],
                    res,
                );
                let object = bake
                    .pixel(Map::ObjectNormal, x, y)
                    .expect("rotated face covered");
                let expected = r * face.normal;
                for (i, (got, normal)) in object.iter().zip(expected.to_array()).enumerate() {
                    let channel = 0.5 + 0.5 * normal;
                    prop_assert!(
                        (got - channel).abs() < 0.02,
                        "rotated normal channel {i}: got {object:?}, expected {channel}"
                    );
                }
            }
        },
    )
    .property_id("P-BAKE-3")
    .title("Rotation leaves tangent normals flat and rotates object-space normals")
    .seed(0x0BA4_E003)
    .runs(8)
    .check();
    if skipped {
        eprintln!("[P-BAKE-3] no wgpu adapter; skipping the real-GPU property");
    }
}

#[tear_pbt::test(profile = "pr")]
fn signed_heights_exr_and_png() {
    let low = plane(0., 0.5, [0., 0.], [1., 1.]);
    let mut skipped = false;
    property(
        r#gen::tuple((
            r#gen::u32_range(8..=16).map(|n| n * 2),
            r#gen::bool(),
            r#gen::u32_range(2..=8),
        )),
        |_, (res, positive, hundredths)| {
            let magnitude = hundredths as f32 * 0.01;
            let height = if positive { magnitude } else { -magnitude };
            let high = plane(height, 1., [0., 0.], [1., 1.]);
            let search = 0.25f32;
            let mut settings = Settings {
                resolution: res,
                maps: vec![Map::Height],
                format: Format::Exr32,
                aa: 1,
                cage_extrusion: search,
                max_ray_distance: search,
                margin_px: 0,
                ..Settings::default()
            };
            settings.validate().unwrap();
            let Some(exr) = try_bake(&low, Some(&high), None, &settings) else {
                skipped = true;
                return;
            };
            prop_assert_eq!(exr.metrics.covered, res * res);
            let mut found_positive = false;
            let mut found_negative = false;
            for y in 0..res {
                for x in 0..res {
                    let pixel = exr.pixel(Map::Height, x, y).expect("height covered");
                    prop_assert!(
                        (pixel[0] - height).abs() < 2e-3,
                        "signed EXR height at ({x},{y}): got {}, expected {height}",
                        pixel[0]
                    );
                    prop_assert!(
                        pixel.iter().all(|v| v.is_finite()),
                        "finite EXR height pixel: {pixel:?}"
                    );
                    found_positive |= pixel[0] > 0.;
                    found_negative |= pixel[0] < 0.;
                }
            }
            prop_assert_eq!(found_positive, positive, "positive heights keep their sign");
            prop_assert_eq!(
                found_negative,
                !positive,
                "negative heights keep their sign"
            );

            settings.format = Format::Png8;
            let Some(png) = try_bake(&low, Some(&high), None, &settings) else {
                skipped = true;
                return;
            };
            let expected = 0.5 + 0.5 * height / search;
            let tolerance = 1.5 / 255. + 1e-3;
            for y in 0..res {
                for x in 0..res {
                    let pixel = png.pixel(Map::Height, x, y).expect("height covered");
                    prop_assert!(
                        (pixel[0] - expected).abs() < tolerance,
                        "normalized PNG height at ({x},{y}): got {}, expected {expected}",
                        pixel[0]
                    );
                }
            }
        },
    )
    .property_id("P-BAKE-4")
    .title("Signed heights stay signed in EXR and normalized by the search range in PNG")
    .seed(0x0BA4_E004)
    .runs(8)
    .check();
    if skipped {
        eprintln!("[P-BAKE-4] no wgpu adapter; skipping the real-GPU property");
    }
}

#[tear_pbt::test(profile = "pr")]
fn bake_is_bit_deterministic() {
    let low = plane(0., 0.5, [0., 0.], [1., 1.]);
    let high = plane(0.05, 1., [0., 0.], [1., 1.]);
    let all_maps = vec![
        Map::Normal,
        Map::ObjectNormal,
        Map::Ao,
        Map::BentNormal,
        Map::Curvature,
        Map::Thickness,
        Map::Height,
        Map::MaterialId,
        Map::VertexColor,
    ];
    let mut skipped = false;
    property(r#gen::u32_range(4..=10).map(|n| n * 2), |_, res| {
        let settings = Settings {
            resolution: res,
            maps: all_maps.clone(),
            format: Format::Png16,
            aa: 1,
            ao_samples: 4,
            cage_extrusion: 0.2,
            max_ray_distance: 0.2,
            margin_px: 2,
            ..Settings::default()
        };
        settings.validate().unwrap();
        let Some(first) = try_bake(&low, Some(&high), None, &settings) else {
            skipped = true;
            return;
        };
        let Some(second) = try_bake(&low, Some(&high), None, &settings) else {
            skipped = true;
            return;
        };
        prop_assert_eq!(first.metrics.covered, second.metrics.covered);
        prop_assert!(
            first.metrics.covered > 0,
            "determinism scene covers some texels"
        );
        for map in &all_maps {
            for y in 0..res {
                for x in 0..res {
                    let a = first.pixel(*map, x, y);
                    let b = second.pixel(*map, x, y);
                    match (a, b) {
                        (None, None) => {}
                        (Some(a), Some(b)) => {
                            prop_assert!(
                                a.iter().all(|v| v.is_finite()),
                                "{map:?} finite at ({x},{y}): {a:?}"
                            );
                            for (i, (left, right)) in a.iter().zip(b).enumerate() {
                                prop_assert_eq!(
                                    left.to_bits(),
                                    right.to_bits(),
                                    "{map:?} channel {i} deterministic at ({x},{y})"
                                );
                            }
                        }
                        _ => prop_assert!(
                            false,
                            "{map:?} coverage differs at ({x},{y}): {a:?} vs {b:?}"
                        ),
                    }
                }
            }
        }
    })
    .property_id("P-BAKE-5")
    .title("Repeated bakes of every map are bit-identical including padded texels")
    .seed(0x0BA4_E005)
    .runs(4)
    .check();
    if skipped {
        eprintln!("[P-BAKE-5] no wgpu adapter; skipping the real-GPU property");
    }
}

#[tear_pbt::test(profile = "pr")]
fn settings_defaults_and_validation() {
    let default = Settings::default();
    let json = serde_json::to_value(&default).unwrap();
    assert_eq!(json["resolution"], 1024);
    assert_eq!(json["maps"], serde_json::json!(["normal"]));
    assert_eq!(json["format"], "png8");
    assert_eq!(json["directx"], serde_json::json!(false));
    assert_eq!(json["aa"], 1);
    assert_eq!(json["ao_samples"], 16);
    assert_eq!(json["ao_distance"], 1.);
    assert_eq!(default.cage_extrusion, 0.1);
    assert_eq!(default.max_ray_distance, 0.1);
    assert_eq!(json["margin_px"], 16);
    assert!(default.validate().is_ok());

    let names = [
        (Map::Normal, "normal"),
        (Map::ObjectNormal, "object_normal"),
        (Map::Ao, "ao"),
        (Map::BentNormal, "bent_normal"),
        (Map::Curvature, "curvature"),
        (Map::Thickness, "thickness"),
        (Map::Height, "height"),
        (Map::MaterialId, "material_id"),
        (Map::VertexColor, "vertex_color"),
    ];
    property(r#gen::u32_range(0..=8), |_, index| {
        let (map, name) = names[index as usize];
        prop_assert_eq!(map.name(), name);
        prop_assert_eq!(serde_json::to_value(map).unwrap(), serde_json::json!(name));
    })
    .property_id("P-BAKE-6")
    .title("Map and Format serialize to their documented lowercase names")
    .seed(0x0BA4_E006)
    .runs(9)
    .check();
    for (format, name, extension) in [
        (Format::Png8, "png8", "png"),
        (Format::Png16, "png16", "png"),
        (Format::Exr32, "exr32", "exr"),
    ] {
        assert_eq!(
            serde_json::to_value(format).unwrap(),
            serde_json::json!(name)
        );
        assert_eq!(format.extension(), extension);
    }

    let reject = [
        Settings {
            resolution: 0,
            ..Settings::default()
        },
        Settings {
            resolution: 4097,
            ..Settings::default()
        },
        Settings {
            aa: 3,
            ..Settings::default()
        },
        Settings {
            ao_samples: 0,
            ..Settings::default()
        },
        Settings {
            ao_samples: 65,
            ..Settings::default()
        },
        Settings {
            cage_extrusion: -0.1,
            ..Settings::default()
        },
        Settings {
            max_ray_distance: 0.,
            ..Settings::default()
        },
        Settings {
            margin_px: 65,
            ..Settings::default()
        },
    ];
    for settings in reject {
        assert!(settings.validate().is_err(), "rejects {settings:?}");
    }
    assert!(
        serde_json::from_str::<Settings>(r#"{"unknown":1}"#).is_err(),
        "deny_unknown_fields rejects unknown keys"
    );
}

#[tear_pbt::test(profile = "pr")]
fn visibility_enclosure() {
    // A receiver in the middle of a closed box. The short projection
    // segment reaches the receiver only; all visibility rays reach a wall.
    let low = plane(0., 0.25, [0., 0.], [1., 1.]);
    let mut enclosed = closed_box().0;
    enclosed.extend_from_slice(&low);
    property(r#gen::u32_range(1..=64), |_, samples| {
        let settings = Settings {
            resolution: 9,
            maps: vec![Map::Ao, Map::BentNormal, Map::Thickness],
            format: Format::Exr32,
            ao_samples: samples,
            ao_distance: 2.,
            ..Settings::default()
        };
        for (source, expected) in [(None, 1.), (Some(enclosed.as_slice()), 0.)] {
            let Some(output) = try_bake(&low, source, None, &settings) else {
                return;
            };
            for y in 0..9 {
                for x in 0..9 {
                    prop_assert_eq!(output.pixel(Map::Ao, x, y), Some([expected; 3]));
                    let thickness = output.pixel(Map::Thickness, x, y).unwrap()[0];
                    prop_assert!((thickness - (1. - expected) * 0.25).abs() < 1e-5);
                    if source.is_some() {
                        let bent = output.pixel(Map::BentNormal, x, y).unwrap();
                        prop_assert!(
                            Vec3::from_array(bent).distance(Vec3::new(0.5, 0.5, 1.)) < 1e-5
                        );
                    }
                }
            }
        }
    })
    .property_id("P-BAKE-7")
    .title("Open sky, enclosed visibility and known interior distance")
    .seed(0x0BA4_E007)
    .runs(8)
    .check();
}

#[path = "support/scene.rs"]
mod scene;

/// Force a failure *after* both replacement and creation, then verify the
/// original contents and the Blender image collection, not just the receipt.
#[tear_pbt::test(profile = "pr")]
fn image_set_rollback() {
    use serde_json::json;
    use std::fs;
    let probe = Settings {
        resolution: 1,
        ..Default::default()
    };
    if try_bake(&plane(0., 1., [0.; 2], [1.; 2]), None, None, &probe).is_none() {
        return;
    }
    property(
        r#gen::tuple((r#gen::bool(), r#gen::u32_range(2..=31))),
        |_, (pack, side)| {
            scene::shared_engine(move |engine| {
                let mut scene = scene::Scene::new(engine);
                let root = tempfile::tempdir().unwrap();
                let previous = root.path().join("normal.png");
                let other = root.path().join("ao.png");
                let bytes = side.to_le_bytes();
                fs::write(&previous, bytes).unwrap();
                let before =
                    scene.js("await bpy.ops.mesh.primitive_plane_add(); return D.images.length;");
                let err = scene
                    .call(
                        "script.run",
                        json!({
                            "root":root.path(), "params":{"pack":pack,"side":side},
                            "code":r#"
const opts={low:"Plane",maps:["normal","ao"],directory:".",pack:params.pack,resolution:params.side};
const out=await ba.bake.maps(opts);
if(out.metrics.covered!==params.side*params.side) throw Error("incomplete first bake");
await ba.bake.maps({...opts, directory:"nested/maps",pack:false});
await ba.bake.maps({...opts,aa:3});"#
                        }),
                    )
                    .expect_err("invalid AA should abort the atomic run");
                assert!(
                    err.message.contains("aa") || err.message.contains("enum"),
                    "{err:?}"
                );
                assert_eq!(fs::read(&previous).unwrap(), bytes);
                assert!(!other.exists());
                assert!(!root.path().join("nested").exists());
                assert_eq!(scene.js("return D.images.length;"), before);
            });
        },
    )
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-BAKE-8")
    .title("An invalid second bake restores replaced files, new files and packed images")
    .runs(4)
    .seed(0x0BA4_E008)
    .check();
}

// ---------------------------------------------------------------------------
// Adversarial GPU-map and snow-map properties
// ---------------------------------------------------------------------------

fn decode_normal(pixel: [f32; 3]) -> Vec3 {
    Vec3::new(pixel[0] * 2. - 1., pixel[1] * 2. - 1., pixel[2] * 2. - 1.)
}

fn bake_error(result: anyhow::Result<ba_core::engine_abi::gpu_hook::bake::Bake>) -> String {
    format!("{:#}", result.unwrap_err())
}

fn snow_mesh(corners: [[f32; 3]; 4], normal: [f32; 3], surface: [f32; 4]) -> SnowMesh {
    let mut mesh = SnowMesh::default();
    for position in corners {
        mesh.positions.push(position);
        mesh.normals.push(normal);
        mesh.surface.push(surface);
    }
    mesh.stain = vec![[0.2, 0.05, 0.01, 0.4]; 4];
    mesh.glaze = vec![0.25; 4];
    mesh.indices = vec![0, 1, 2, 0, 2, 3];
    mesh
}

fn snow_finite(baked: &BakedSnowMaps) -> bool {
    baked.height_m.iter().all(|v| v.is_finite())
        && baked.normal.iter().flatten().all(|v| v.is_finite())
        && baked.delta.iter().flatten().all(|v| v.is_finite())
        && baked.stain.iter().flatten().all(|v| v.is_finite())
        && baked.soak.iter().flatten().all(|v| v.is_finite())
        && baked.height_min.is_finite()
        && baked.height_max.is_finite()
        && baked.delta_max_abs.is_finite()
        && baked.melt_max.is_finite()
}

#[tear_pbt::test(profile = "pr")]
fn steep_sloped_all_maps_and_odd_resolutions() {
    const RESOLUTIONS: [u32; 12] = [1, 2, 3, 5, 7, 9, 11, 13, 15, 17, 23, 31];
    let mut skipped = false;
    property(
        r#gen::tuple((r#gen::u32_range(0..=11), r#gen::f64_range(5.0..=80.0))),
        |_, (resolution_index, angle)| {
            let res = RESOLUTIONS[resolution_index as usize];
            let rotation = Quat::from_rotation_x((angle as f32).to_radians());
            let mesh = rotate(&plane(0., 0.5, [0., 0.], [1., 1.]), rotation);
            let expected_normal = rotation * Vec3::Z;
            let maps = vec![
                Map::Normal,
                Map::ObjectNormal,
                Map::Ao,
                Map::BentNormal,
                Map::Curvature,
                Map::Thickness,
                Map::Height,
                Map::MaterialId,
                Map::VertexColor,
            ];
            let settings = Settings {
                resolution: res,
                maps: maps.clone(),
                format: Format::Exr32,
                aa: 1,
                ao_samples: 8,
                cage_extrusion: 0.2,
                max_ray_distance: 0.2,
                margin_px: 0,
                ..Settings::default()
            };
            settings.validate().unwrap();
            let Some(bake) = try_bake(&mesh, None, None, &settings) else {
                skipped = true;
                return;
            };
            prop_assert_eq!(bake.metrics.covered, res * res);
            for y in 0..res {
                for x in 0..res {
                    for map in &maps {
                        let pixel = bake.pixel(*map, x, y).expect("every texel covered");
                        prop_assert!(
                            pixel.iter().all(|v| v.is_finite()),
                            "{map:?} non-finite at ({x},{y}) res {res}: {pixel:?}"
                        );
                    }
                    let tangent = bake.pixel(Map::Normal, x, y).unwrap();
                    let decoded = decode_normal(tangent);
                    prop_assert!(
                        (decoded.length() - 1.).abs() < 1e-3,
                        "tangent normal is not unit length at ({x},{y}): {decoded:?}"
                    );
                    for (i, channel) in tangent.iter().enumerate() {
                        let expected = if i == 2 { 1. } else { 0.5 };
                        prop_assert!(
                            (channel - expected).abs() < 1e-3,
                            "self-baked tangent normal at ({x},{y}): {tangent:?}"
                        );
                    }
                    let object = bake.pixel(Map::ObjectNormal, x, y).unwrap();
                    for (i, channel) in object.iter().enumerate() {
                        let expected = 0.5 + 0.5 * expected_normal[i];
                        prop_assert!(
                            (channel - expected).abs() < 1e-3,
                            "object normal channel {i} at ({x},{y}) res {res}: got {object:?}"
                        );
                    }
                    let bent = decode_normal(bake.pixel(Map::BentNormal, x, y).unwrap());
                    prop_assert!(
                        (bent.length() - 1.).abs() < 1e-3,
                        "bent normal is not unit length at ({x},{y}): {bent:?}"
                    );
                    let ao = bake.pixel(Map::Ao, x, y).unwrap()[0];
                    prop_assert!(
                        (ao - 1.).abs() < 1e-3,
                        "open plane AO at ({x},{y}): {ao}"
                    );
                    let curvature = bake.pixel(Map::Curvature, x, y).unwrap()[0];
                    prop_assert!(
                        (curvature - 0.5).abs() < 1e-3,
                        "flat curvature at ({x},{y}): {curvature}"
                    );
                    let thickness = bake.pixel(Map::Thickness, x, y).unwrap()[0];
                    prop_assert!(
                        thickness.abs() < 1e-4,
                        "open plane thickness at ({x},{y}): {thickness}"
                    );
                    let height = bake.pixel(Map::Height, x, y).unwrap()[0];
                    prop_assert!(
                        height.abs() < 1e-4,
                        "self-bake height at ({x},{y}): {height}"
                    );
                    prop_assert_eq!(
                        bake.pixel(Map::MaterialId, x, y).unwrap(),
                        [0., 0., 0.]
                    );
                    let color = bake.pixel(Map::VertexColor, x, y).unwrap();
                    for channel in color {
                        prop_assert!(
                            (channel - 0.5).abs() < 1e-3,
                            "constant vertex color at ({x},{y}): {color:?}"
                        );
                    }
                }
            }
        },
    )
    .property_id("P-BAKE-9")
    .title("Steep sloped meshes bake every exposed map finite and unit-length at odd and prime resolutions")
    .seed(0x0BA4_E009)
    .runs(6)
    .check();
    if skipped {
        eprintln!("[P-BAKE-9] no wgpu adapter; skipping the real-GPU property");
    }
    let probe = Settings {
        resolution: 3,
        maps: vec![Map::Normal],
        margin_px: 0,
        ..Settings::default()
    };
    if let Some(only_normal) = try_bake(&plane(0., 0.5, [0., 0.], [1., 1.]), None, None, &probe) {
        assert_eq!(only_normal.pixel(Map::Ao, 0, 0), None);
        assert!(only_normal.pixel(Map::Normal, 0, 0).is_some());
        assert_eq!(only_normal.pixel(Map::Normal, 3, 0), None);
    }
}

#[tear_pbt::test(profile = "pr")]
fn out_of_range_uvs_clip_to_the_unit_square() {
    const RECTS: [([f32; 2], [f32; 2]); 4] = [
        ([-0.5, 0.], [0.5, 1.]),
        ([-0.25, -0.25], [0.75, 0.75]),
        ([0.25, 0.25], [1.5, 1.5]),
        ([-1., -1.], [2., 2.]),
    ];
    let mut skipped = false;
    property(
        r#gen::tuple((
            r#gen::u32_range(2..=6).map(|n| n * 4),
            r#gen::u32_range(0..=3),
        )),
        |_, (res, rect_index)| {
            let (uv_min, uv_max) = RECTS[rect_index as usize];
            let mesh = plane(0., 0.5, uv_min, uv_max);
            let settings = Settings {
                resolution: res,
                maps: vec![Map::Normal],
                format: Format::Exr32,
                aa: 1,
                margin_px: 0,
                ..Settings::default()
            };
            let Some(bake) = try_bake(&mesh, None, None, &settings) else {
                skipped = true;
                return;
            };
            let mut expected_covered = 0u32;
            for y in 0..res {
                for x in 0..res {
                    let u = (x as f32 + 0.5) / res as f32;
                    let v = 1. - (y as f32 + 0.5) / res as f32;
                    let inside = u >= uv_min[0]
                        && u <= uv_max[0]
                        && v >= uv_min[1]
                        && v <= uv_max[1];
                    let pixel = bake.pixel(Map::Normal, x, y);
                    prop_assert_eq!(
                        pixel.is_some(),
                        inside,
                        "UV rect {rect_index} res {res} coverage at ({x},{y})"
                    );
                    if inside {
                        expected_covered += 1;
                        let pixel = pixel.unwrap();
                        for (i, channel) in pixel.iter().enumerate() {
                            let expected = if i == 2 { 1. } else { 0.5 };
                            prop_assert!(
                                (channel - expected).abs() < 1e-3,
                                "clipped plane normal at ({x},{y}): {pixel:?}"
                            );
                        }
                    }
                }
            }
            prop_assert_eq!(bake.metrics.covered, expected_covered);
            prop_assert!(expected_covered > 0);
        },
    )
    .property_id("P-BAKE-10")
    .title("Out-of-range UV islands clip exactly to the unit square and keep their flat tangent normal")
    .seed(0x0BA4_E010)
    .runs(8)
    .check();
    if skipped {
        eprintln!("[P-BAKE-10] no wgpu adapter; skipping the real-GPU property");
    }
}

#[tear_pbt::test(profile = "pr")]
fn overlapping_uv_islands_are_finite_and_deterministic() {
    let mut mesh = Vec::new();
    for material in [0u32, 7] {
        let mut island = quad(
            Vec3::ZERO,
            Vec3::new(0.5, 0., 0.),
            Vec3::new(0., 0.5, 0.),
            Vec3::Z,
            [0., 0.],
            [1., 1.],
        );
        for triangle in &mut island {
            triangle.material = material;
        }
        mesh.extend(island);
    }
    let mut skipped = false;
    property(r#gen::u32_range(2..=8).map(|n| n * 2), |_, res| {
        let settings = Settings {
            resolution: res,
            maps: vec![Map::Normal, Map::ObjectNormal, Map::MaterialId],
            format: Format::Exr32,
            aa: 1,
            margin_px: 0,
            ..Settings::default()
        };
        let Some(first) = try_bake(&mesh, None, None, &settings) else {
            skipped = true;
            return;
        };
        let Some(second) = try_bake(&mesh, None, None, &settings) else {
            skipped = true;
            return;
        };
        prop_assert_eq!(first.metrics.covered, res * res);
        for y in 0..res {
            for x in 0..res {
                for map in &settings.maps {
                    let pixel = first.pixel(*map, x, y).unwrap();
                    prop_assert!(
                        pixel.iter().all(|v| v.is_finite()),
                        "overlap {map:?} non-finite at ({x},{y}): {pixel:?}"
                    );
                    let repeat = second.pixel(*map, x, y).unwrap();
                    for (left, right) in pixel.iter().zip(repeat) {
                        prop_assert_eq!(
                            left.to_bits(),
                            right.to_bits(),
                            "overlap {map:?} deterministic at ({x},{y})"
                        );
                    }
                }
                let tangent = decode_normal(first.pixel(Map::Normal, x, y).unwrap());
                prop_assert!(
                    (tangent.length() - 1.).abs() < 1e-3,
                    "overlapping island tangent normal at ({x},{y}): {tangent:?}"
                );
                let object = decode_normal(first.pixel(Map::ObjectNormal, x, y).unwrap());
                prop_assert!(
                    (object.length() - 1.).abs() < 1e-3,
                    "overlapping island object normal at ({x},{y}): {object:?}"
                );
                let id = first.pixel(Map::MaterialId, x, y).unwrap();
                let byte = (id[0] * 255.).round();
                prop_assert!(
                    byte == 0. || byte == 7.,
                    "overlapping material id at ({x},{y}): {id:?}"
                );
                prop_assert!(
                    id[1] == 0. && id[2] == 0.,
                    "material id high bytes at ({x},{y}): {id:?}"
                );
            }
        }
    })
    .property_id("P-BAKE-11")
    .title("Overlapping UV islands pick one face deterministically with finite unit normals and encoded material ids")
    .seed(0x0BA4_E011)
    .runs(6)
    .check();
    if skipped {
        eprintln!("[P-BAKE-11] no wgpu adapter; skipping the real-GPU property");
    }
}

#[tear_pbt::test(profile = "pr")]
fn steep_high_geometry_normal_height_and_vertex_color() {
    const SLOPES: [f32; 4] = [0.5, 1.0, 2.75, -2.0];
    let mut skipped = false;
    property(
        r#gen::tuple((
            r#gen::u32_range(2..=10).map(|n| n * 2),
            r#gen::u32_range(0..=3),
        )),
        |_, (res, slope_index)| {
            let slope = SLOPES[slope_index as usize];
            let low = plane(0., 0.5, [0., 0.], [1., 1.]);
            let a = Vec3::new(0.5, 0., 0.5 * slope);
            let b = Vec3::new(0., 0.5, 0.);
            let surface_normal = a.cross(b).normalize();
            let mut high = quad(
                Vec3::new(0., 0., 2.),
                a,
                b,
                surface_normal,
                [0., 0.],
                [1., 1.],
            );
            for triangle in &mut high {
                for corner in &mut triangle.corners {
                    corner.color = [corner.uv[0], corner.uv[1], 0.25];
                }
            }
            let settings = Settings {
                resolution: res,
                maps: vec![
                    Map::Normal,
                    Map::ObjectNormal,
                    Map::Height,
                    Map::VertexColor,
                ],
                format: Format::Exr32,
                aa: 1,
                cage_extrusion: 4.,
                max_ray_distance: 4.,
                margin_px: 0,
                ..Settings::default()
            };
            settings.validate().unwrap();
            let Some(bake) = try_bake(&low, Some(&high), None, &settings) else {
                skipped = true;
                return;
            };
            prop_assert_eq!(bake.metrics.covered, res * res);
            let length = (1. + slope * slope).sqrt();
            let expected_tangent = Vec3::new(-slope, 0., 1.) / length;
            let expected_encoded = [
                0.5 + 0.5 * expected_tangent.x,
                0.5,
                0.5 + 0.5 * expected_tangent.z,
            ];
            for y in 0..res {
                for x in 0..res {
                    let u = (x as f32 + 0.5) / res as f32;
                    let v = 1. - (y as f32 + 0.5) / res as f32;
                    let expected_height = 2. + slope * (u - 0.5);
                    let height = bake.pixel(Map::Height, x, y).unwrap()[0];
                    prop_assert!(
                        (height - expected_height).abs() < 5e-3,
                        "height at ({x},{y}) slope {slope}: got {height}, expected {expected_height}"
                    );
                    let color = bake.pixel(Map::VertexColor, x, y).unwrap();
                    for (channel, expected) in color.iter().zip([u, v, 0.25]) {
                        prop_assert!(
                            (channel - expected).abs() < 2e-3,
                            "vertex color at ({x},{y}): got {color:?}, expected ({u},{v},0.25)"
                        );
                    }
                    let normal = bake.pixel(Map::Normal, x, y).unwrap();
                    let decoded = decode_normal(normal);
                    prop_assert!(
                        (decoded.length() - 1.).abs() < 1e-3,
                        "steep high tangent normal at ({x},{y}): {decoded:?}"
                    );
                    for (i, channel) in normal.iter().enumerate() {
                        prop_assert!(
                            (channel - expected_encoded[i]).abs() < 5e-3,
                            "tangent normal channel {i} at ({x},{y}) slope {slope}: got {normal:?}, expected {expected_encoded:?}"
                        );
                    }
                    let object = bake.pixel(Map::ObjectNormal, x, y).unwrap();
                    let decoded_object = decode_normal(object);
                    prop_assert!(
                        (decoded_object.length() - 1.).abs() < 1e-3,
                        "steep high object normal at ({x},{y}): {decoded_object:?}"
                    );
                    for (i, channel) in object.iter().enumerate() {
                        prop_assert!(
                            (channel - expected_encoded[i]).abs() < 5e-3,
                            "object normal channel {i} at ({x},{y}): got {object:?}"
                        );
                    }
                }
            }
        },
    )
    .property_id("P-BAKE-12")
    .title("Steep high geometry bakes exact signed height, unit tangent normals and affine vertex colour (albedo)")
    .seed(0x0BA4_E012)
    .runs(8)
    .check();
    if skipped {
        eprintln!("[P-BAKE-12] no wgpu adapter; skipping the real-GPU property");
    }
}

#[tear_pbt::test(profile = "pr")]
fn bake_rejects_empty_missing_and_degenerate_inputs() {
    property(r#gen::u32_range(1..=64), |_, res| {
        let settings = Settings {
            resolution: res,
            maps: vec![Map::Normal],
            margin_px: 0,
            ..Settings::default()
        };
        let valid = plane(0., 0.5, [0., 0.], [1., 1.]);
        prop_assert!(
            bake_error(bake(&[], None, None, &settings))
                .contains("expected 1..650000 triangles per mesh")
        );
        let empty_high: &[Triangle] = &[];
        prop_assert!(
            bake_error(bake(&valid, Some(empty_high), None, &settings))
                .contains("expected 1..650000 triangles per mesh")
        );
        prop_assert!(
            bake_error(bake(&valid, None, Some(&valid), &settings))
                .contains("cage requires high and matching low topology")
        );
        prop_assert!(
            bake_error(bake(&valid, Some(&valid), Some(&valid[..1]), &settings))
                .contains("cage requires high and matching low topology")
        );
        let mut outside = plane(0., 0.5, [2., 0.], [3., 1.]);
        prop_assert!(
            bake_error(bake(&outside, None, None, &settings))
                .contains("no nondegenerate UV triangles in [0,1]")
        );
        for triangle in &mut outside {
            for corner in &mut triangle.corners {
                corner.uv = [0.25, 0.25];
            }
        }
        prop_assert!(
            bake_error(bake(&outside, None, None, &settings))
                .contains("no nondegenerate UV triangles in [0,1]")
        );
        let mut zero_normal = valid.clone();
        zero_normal[0].corners[0].normal = [0., 0., 0.];
        prop_assert!(
            bake_error(bake(&zero_normal, None, None, &settings))
                .contains("invalid corner or zero normal")
        );
        let mut nan_uv = valid.clone();
        nan_uv[0].corners[1].uv = [f32::NAN, 0.];
        prop_assert!(
            bake_error(bake(&nan_uv, None, None, &settings))
                .contains("invalid corner or zero normal")
        );
        let mut bad_material = valid.clone();
        bad_material[0].material = 1 << 24;
        prop_assert!(
            bake_error(bake(&bad_material, None, None, &settings))
                .contains("material index exceeds RGB24")
        );
        let mut collapsed = valid.clone();
        for triangle in &mut collapsed {
            for corner in &mut triangle.corners {
                corner.position = [0., 0., 0.];
            }
        }
        prop_assert!(
            bake_error(bake(&collapsed, None, None, &settings))
                .contains("source has zero or non-finite extent")
        );
    })
    .property_id("P-BAKE-13")
    .title("Map baking rejects empty meshes, invalid cages, non-finite corners, degenerate UVs and collapsed geometry before touching a GPU")
    .seed(0x0BA4_E013)
    .runs(8)
    .check();
}

#[test]
fn excessive_uv_overlap_is_rejected_before_gpu() {
    let triangle = plane(0., 0.5, [0., 0.], [1., 1.])[0];
    let mesh = vec![triangle; 62];
    let settings = Settings {
        resolution: 4096,
        maps: vec![Map::Normal],
        margin_px: 0,
        ..Settings::default()
    };
    let error = format!("{:#}", bake(&mesh, None, None, &settings).unwrap_err());
    assert!(
        error.contains("excessive UV overlap"),
        "expected excessive UV overlap rejection, got: {error}"
    );
}

#[tear_pbt::test(profile = "pr")]
fn snow_bake_sloped_non_square_is_analytic_and_deterministic() {
    property(
        r#gen::tuple((
            r#gen::u32_range(1..=23),
            r#gen::bool(),
            r#gen::i32_range(-200..=200),
            r#gen::i32_range(-200..=200),
        )),
        |_, (base, tall, ax_hundredths, ay_hundredths)| {
            let (width, height) = if tall {
                (base + 1, base)
            } else {
                (base, base + 1)
            };
            let ax = ax_hundredths as f32 / 100.;
            let ay = ay_hundredths as f32 / 100.;
            let z = |x: f32, y: f32| 1. + ax * x + ay * y;
            let corners = [
                [-1., -1., z(-1., -1.)],
                [1., -1., z(1., -1.)],
                [1., 1., z(1., 1.)],
                [-1., 1., z(-1., 1.)],
            ];
            let normal = Vec3::new(-ax, -ay, 1.).normalize();
            let mesh = snow_mesh(corners, normal.to_array(), [0.4, 0.2, 0.1, 0.8]);
            let params = SnowBakeParams {
                width,
                height,
                projection: SnowProjection::WorldRegion {
                    min: [-1., -1., -6.],
                    max: [1., 1., 6.],
                },
                normal_space: SnowNormalSpace::World,
                margin_px: 0,
            };
            let first = bake_maps(&mesh, None, &params).unwrap();
            let second = bake_maps(&mesh, None, &params).unwrap();
            prop_assert_eq!(first.width, width);
            prop_assert_eq!(first.height, height);
            let total = (width * height) as usize;
            prop_assert_eq!(first.covered.len(), total);
            prop_assert_eq!(
                first.covered_count,
                total as u64,
                "sloped snow quad covers every texel of a {width}x{height} map"
            );
            prop_assert!(snow_finite(&first));
            let expected_encoded = [
                0.5 + 0.5 * normal.x,
                0.5 + 0.5 * normal.y,
                0.5 + 0.5 * normal.z,
            ];
            for row in 0..height {
                for col in 0..width {
                    let index = (row * width + col) as usize;
                    let x = -1. + (col as f32 + 0.5) / width as f32 * 2.;
                    let y = 1. - (row as f32 + 0.5) / height as f32 * 2.;
                    let expected_height = z(x, y);
                    prop_assert!(
                        (first.height_m[index] - expected_height).abs() < 2e-3,
                        "snow height at ({col},{row}) {width}x{height}: got {}, expected {expected_height}",
                        first.height_m[index]
                    );
                    let normal = first.normal[index];
                    for (channel, expected) in normal.iter().zip(expected_encoded) {
                        prop_assert!(
                            (channel - expected).abs() < 2e-3,
                            "snow normal at ({col},{row}): got {normal:?}, expected {expected_encoded:?}"
                        );
                    }
                    let decoded = decode_normal(normal);
                    prop_assert!(
                        (decoded.length() - 1.).abs() < 2e-3,
                        "snow normal unit length at ({col},{row}): {decoded:?}"
                    );
                    prop_assert!(
                        first.delta[index][0].abs() < 1e-4,
                        "snow delta without an initial frame at ({col},{row}): {:?}",
                        first.delta[index]
                    );
                    prop_assert!(
                        first.stain[index]
                            .iter()
                            .zip([0.2, 0.05, 0.01, 0.4])
                            .all(|(got, expected)| (got - expected).abs() < 1e-5),
                        "snow stain at ({col},{row}): {:?}",
                        first.stain[index]
                    );
                    prop_assert!(
                        first.soak[index]
                            .iter()
                            .zip([0.4, 0.1, 0.2, 0.25])
                            .all(|(got, expected)| (got - expected).abs() < 1e-5),
                        "snow soak at ({col},{row}): {:?}",
                        first.soak[index]
                    );
                }
            }
            prop_assert!(first == second, "snow bake is deterministic across repeated calls");
        },
    )
    .property_id("P-SNOW-BAKE-1")
    .title("Sloped snow world-region bakes at non-square sizes are analytic, finite, unit-normal and deterministic")
    .seed(0x0BA4_E014)
    .runs(12)
    .check();
}

#[tear_pbt::test(profile = "pr")]
fn snow_bake_target_uv_overlapping_clipped_non_square() {
    property(
        r#gen::tuple((r#gen::u32_range(1..=23), r#gen::bool())),
        |_, (base, tall)| {
            let (width, height) = if tall {
                (base + 1, base)
            } else {
                (base, base + 1)
            };
            let snow = snow_mesh(
                [[-2., -2., 0.], [2., -2., 0.], [2., 2., 0.], [-2., 2., 0.]],
                [0., 0., 1.],
                [0.4, 0.2, 0.1, 0.8],
            );
            let flat_normal = [0., 0., 1.];
            let tilted_normal = Vec3::new(1., 0., 1.).normalize().to_array();
            let positions = [
                [-1., -1., 1.],
                [1., -1., 1.],
                [1., 1., 1.],
                [-1., 1., 1.],
            ];
            let uvs = [[-0.5, 0.], [0.5, 0.], [0.5, 1.], [-0.5, 1.]];
            let mut triangles = Vec::new();
            for normal in [flat_normal, tilted_normal] {
                triangles.push(UvTargetTri {
                    pos: [positions[0], positions[1], positions[2]],
                    normal: [normal; 3],
                    uv: [uvs[0], uvs[1], uvs[2]],
                });
                triangles.push(UvTargetTri {
                    pos: [positions[0], positions[2], positions[3]],
                    normal: [normal; 3],
                    uv: [uvs[0], uvs[2], uvs[3]],
                });
            }
            let params = SnowBakeParams {
                width,
                height,
                projection: SnowProjection::TargetUv {
                    triangles: &triangles,
                },
                normal_space: SnowNormalSpace::Tangent,
                margin_px: 0,
            };
            let first = bake_maps(&snow, None, &params).unwrap();
            let second = bake_maps(&snow, None, &params).unwrap();
            prop_assert_eq!(first.width, width);
            prop_assert_eq!(first.height, height);
            let covered_columns = width.div_ceil(2);
            let expected = u64::from(covered_columns) * u64::from(height);
            prop_assert_eq!(
                first.covered_count,
                expected,
                "clipped target UV coverage for {width}x{height}: got {}",
                first.covered_count
            );
            prop_assert!(snow_finite(&first));
            let half = 0.5 / 2f32.sqrt();
            let expected_encoded = [0.5 - half, 0.5, 0.5 + half];
            for row in 0..height {
                for col in 0..width {
                    let index = (row * width + col) as usize;
                    let hit = col < covered_columns;
                    prop_assert_eq!(
                        first.covered[index],
                        hit,
                        "target UV coverage at ({col},{row}) {width}x{height}"
                    );
                    if first.covered[index] {
                        let normal = first.normal[index];
                        let decoded = decode_normal(normal);
                        prop_assert!(
                            (decoded.length() - 1.).abs() < 2e-3,
                            "snow tangent normal unit length at ({col},{row}): {decoded:?}"
                        );
                        for (channel, expected) in normal.iter().zip(expected_encoded) {
                            prop_assert!(
                                (channel - expected).abs() < 5e-3,
                                "snow tangent normal at ({col},{row}): got {normal:?}, expected {expected_encoded:?}"
                            );
                        }
                    }
                }
            }
            prop_assert!(first == second, "target UV snow bake is deterministic");
        },
    )
    .property_id("P-SNOW-BAKE-2")
    .title("Overlapping target-UV triangles clip out-of-range UVs exactly at non-square sizes and keep unit tangent normals")
    .seed(0x0BA4_E015)
    .runs(12)
    .check();
}

#[tear_pbt::test(profile = "pr")]
fn snow_bake_rejects_bad_and_empty_targets() {
    property(r#gen::u32_range(1..=32), |_, side| {
        let valid = snow_mesh(
            [[-1., -1., 1.], [1., -1., 1.], [1., 1., 1.], [-1., 1., 1.]],
            [0., 0., 1.],
            [0.4, 0.2, 0.1, 0.8],
        );
        let region = SnowProjection::WorldRegion {
            min: [-1., -1., 0.],
            max: [1., 1., 2.],
        };
        let zero_width = bake_maps(
            &valid,
            None,
            &SnowBakeParams {
                width: 0,
                height: side,
                projection: region,
                normal_space: SnowNormalSpace::World,
                margin_px: 0,
            },
        )
        .unwrap_err()
        .to_string();
        prop_assert!(
            zero_width.contains("dimensions must be non-zero"),
            "{zero_width}"
        );
        let zero_height = bake_maps(
            &valid,
            None,
            &SnowBakeParams {
                width: side,
                height: 0,
                projection: region,
                normal_space: SnowNormalSpace::World,
                margin_px: 0,
            },
        )
        .unwrap_err()
        .to_string();
        prop_assert!(
            zero_height.contains("dimensions must be non-zero"),
            "{zero_height}"
        );
        let empty_target = bake_maps(
            &valid,
            None,
            &SnowBakeParams {
                width: side,
                height: side + 1,
                projection: SnowProjection::TargetUv { triangles: &[] },
                normal_space: SnowNormalSpace::Tangent,
                margin_px: 0,
            },
        )
        .unwrap_err()
        .to_string();
        prop_assert!(
            empty_target.contains("has no triangles"),
            "{empty_target}"
        );
        let bad_tri = [UvTargetTri {
            pos: [[0., 0., 0.], [1., 0., 0.], [0., f32::NAN, 0.]],
            normal: [[0., 0., 1.]; 3],
            uv: [[0., 0.], [1., 0.], [0., 1.]],
        }];
        let non_finite_target = bake_maps(
            &valid,
            None,
            &SnowBakeParams {
                width: side,
                height: side + 1,
                projection: SnowProjection::TargetUv {
                    triangles: &bad_tri,
                },
                normal_space: SnowNormalSpace::Tangent,
                margin_px: 0,
            },
        )
        .unwrap_err()
        .to_string();
        prop_assert!(
            non_finite_target.contains("non-finite"),
            "{non_finite_target}"
        );
        let inverted = bake_maps(
            &valid,
            None,
            &SnowBakeParams {
                width: side,
                height: side,
                projection: SnowProjection::WorldRegion {
                    min: [0., -1., 0.],
                    max: [-1., 1., 2.],
                },
                normal_space: SnowNormalSpace::World,
                margin_px: 0,
            },
        )
        .unwrap_err()
        .to_string();
        prop_assert!(inverted.contains("max.x > min.x"), "{inverted}");
        let non_finite_region = bake_maps(
            &valid,
            None,
            &SnowBakeParams {
                width: side,
                height: side,
                projection: SnowProjection::WorldRegion {
                    min: [f32::INFINITY, -1., 0.],
                    max: [1., 1., 2.],
                },
                normal_space: SnowNormalSpace::World,
                margin_px: 0,
            },
        )
        .unwrap_err()
        .to_string();
        prop_assert!(non_finite_region.contains("finite"), "{non_finite_region}");
        let mut bad_normals = valid.clone();
        bad_normals.normals.pop();
        let normals_error = bake_maps(
            &bad_normals,
            None,
            &SnowBakeParams {
                width: side,
                height: side,
                projection: region,
                normal_space: SnowNormalSpace::World,
                margin_px: 0,
            },
        )
        .unwrap_err()
        .to_string();
        prop_assert!(
            normals_error.contains("has 3 normals for 4 vertices"),
            "{normals_error}"
        );
        let mut bad_index = valid.clone();
        bad_index.indices[0] = 4;
        let index_error = bake_maps(
            &bad_index,
            None,
            &SnowBakeParams {
                width: side,
                height: side,
                projection: region,
                normal_space: SnowNormalSpace::World,
                margin_px: 0,
            },
        )
        .unwrap_err()
        .to_string();
        prop_assert!(
            index_error.contains("index 4 is outside 4 vertices"),
            "{index_error}"
        );
        let mut nan_position = valid.clone();
        nan_position.positions[0][0] = f32::NAN;
        let position_error = bake_maps(
            &nan_position,
            None,
            &SnowBakeParams {
                width: side,
                height: side,
                projection: region,
                normal_space: SnowNormalSpace::World,
                margin_px: 0,
            },
        )
        .unwrap_err()
        .to_string();
        prop_assert!(
            position_error.contains("non-finite position"),
            "{position_error}"
        );
        let baked = bake_maps(
            &SnowMesh::default(),
            None,
            &SnowBakeParams {
                width: side,
                height: side + 1,
                projection: region,
                normal_space: SnowNormalSpace::World,
                margin_px: 0,
            },
        )
        .unwrap();
        prop_assert_eq!(baked.width, side);
        prop_assert_eq!(baked.height, side + 1);
        prop_assert_eq!(baked.covered_count, 0);
        prop_assert!(baked.covered.iter().all(|hit| !hit));
        prop_assert!(snow_finite(&baked));
        prop_assert!(baked.normal.iter().all(|normal| *normal == [0.5, 0.5, 1.]));
        prop_assert!(baked.height_m.iter().all(|height| *height == 0.));
    })
    .property_id("P-SNOW-BAKE-3")
    .title("Snow baking rejects zero sizes, empty or non-finite target UVs, bad regions and malformed snow meshes while an empty mesh yields finite zero coverage")
    .seed(0x0BA4_E016)
    .runs(8)
    .check();
}
