//! P-BAKE: seeded analytic GPU properties of ba-bake-gpu.
//!
//! Each property builds a tiny analytic mesh whose expected baked values are known in
//! closed form. It acquires a real wgpu adapter through `bake`; without one the property
//! skips rather than failing on a headless machine.

use ba_bake_gpu::{Corner, Format, Map, Settings, Triangle, bake};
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
) -> Option<ba_bake_gpu::Bake> {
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
            blender_sys::shared_engine(move |engine| {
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
