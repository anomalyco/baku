use super::*;
use glam::Vec3;
use image::Rgba;
use serde_json::json;
use std::io::Cursor;

fn png(img: RgbaImage) -> Vec<u8> {
    let mut out = Cursor::new(Vec::new());
    img.write_to(&mut out, image::ImageFormat::Png).unwrap();
    out.into_inner()
}

#[test]
fn cubic_is_linear_and_suppresses_negative_alpha_lobes() {
    let gray = RgbaImage::from_fn(2, 2, |x, _| {
        Rgba([x as u8 * 255, x as u8 * 255, x as u8 * 255, 255])
    });
    let dst = extract(&gray, [[0., 0.], [1., 0.], [1., 1.], [0., 1.]], 3).unwrap();
    assert_eq!(dst[(1, 1)].0, [188, 188, 188, 255]);
    let stripe = RgbaImage::from_fn(5, 5, |x, y| {
        if x == 0 && y == 0 {
            Rgba([255; 4])
        } else {
            Rgba([255, 0, 255, 0])
        }
    });
    let dst = extract(&stripe, [[0., 0.], [4., 0.], [4., 4.], [0., 4.]], 9).unwrap();
    assert_eq!(dst[(3, 0)].0, [0; 4]);
    assert!(dst.pixels().all(|c| c[3] != 0 || c.0 == [0; 4]));
}

#[test]
fn transparent_neighbors_and_trailing_storage_are_not_samples() {
    let mut data = vec![0; 4 * 6 * 6 + 24];
    for (i, p) in data[..144].as_chunks_mut::<4>().0.iter_mut().enumerate() {
        p.copy_from_slice(if i % 6 == 0 {
            &[255, 0, 0, 0]
        } else {
            &[24, 120, 96, 255]
        });
    }
    data[144..].fill(97);
    let mut img = RgbaImage::from_raw(6, 6, data).unwrap();
    delight(&mut img, Lighting::default());
    let detail = lighting::detail(&img, false);
    assert!(
        detail
            .normal
            .as_chunks::<3>()
            .0
            .iter()
            .all(|n| *n == [128, 128, 255])
    );
    assert!(detail.roughness.iter().all(|&r| r == 105));
    tile(&mut img);
    assert!(img.as_raw()[144..].iter().all(|&v| v == 97));
    assert!(png_maps(&img, None, true, true).is_ok());
}

fn scene(blocker: bool, split: bool) -> Mesh {
    let (mut p, mut uv, mut tris) = (vec![], vec![], vec![]);
    let mut add = |x0: f32, x1: f32, z: f32, u0: f32, u1: f32, reverse: bool| {
        let i = p.len();
        p.extend([[x0, -1., z], [x1, -1., z], [x1, 1., z], [x0, 1., z]]);
        uv.extend([[u0, 0.], [u1, 0.], [u1, 1.], [u0, 1.]]);
        for mut face in [[i, i + 1, i + 2], [i, i + 2, i + 3]] {
            if reverse {
                face.swap(0, 2)
            }
            tris.push(face)
        }
    };
    if split {
        add(-1., 0., 0., 0., 0.5, false);
        add(0., 1., 0., 0.5, 1., true);
    } else {
        add(-1., 1., 0., 0., 1., false)
    }
    if blocker {
        add(-1., 0., 1., 0., 0., false)
    }
    let bytes = json!({"positions":p,"uvs":uv,"triangles":tris})
        .to_string()
        .into_bytes();
    Mesh::load_with(Path::new("model.json"), None, &|_| Ok(bytes.clone())).unwrap()
}
fn camera(image: &str) -> serde_json::Value {
    json!({"image":image,"eye":[0,0,2],"up":[0,1,0],"target":[0,0,0],"ortho_width":2})
}
fn bake(
    mesh: &Mesh,
    cameras: serde_json::Value,
    photo: &impl Fn(&Path) -> Vec<u8>,
) -> Result<Projection> {
    project_with(mesh, Path::new("views"), 512, None, None, 0, &|p| {
        Ok(if p == Path::new("views") {
            cameras.to_string().into_bytes()
        } else {
            photo(p)
        })
    })
}

#[test]
fn bilinear_footprint_cannot_cross_an_occluder() {
    let image = png(RgbaImage::from_fn(2, 2, |x, _| {
        if x == 0 {
            Rgba([0, 255, 0, 255])
        } else {
            Rgba([255, 0, 0, 255])
        }
    }));
    let result = bake(&scene(true, false), json!([camera("photo")]), &|_| {
        image.clone()
    })
    .unwrap();
    assert_eq!(result.albedo[(256, 260)].0, [255, 0, 0, 255]);
    assert_eq!(result.coverage[(255, 260)][0], 0);
    assert!(result.coverage[(256, 260)][0] > 0);
    assert_eq!(result.coverage_pct, 50.);
}

#[test]
fn two_views_mix_in_linear_light_without_diagonal_self_hits() {
    let result = bake(
        &scene(false, false),
        json!([camera("black"), camera("white")]),
        &|path| {
            let v = if path == Path::new("white") { 255 } else { 0 };
            png(RgbaImage::from_pixel(16, 16, Rgba([v, v, v, 255])))
        },
    )
    .unwrap();
    assert_eq!(result.coverage_pct, 100.);
    assert!(result.albedo.pixels().all(|p| p.0 == [188, 188, 188, 255]));
}

#[test]
fn touching_charts_do_not_connect_by_pixel_adjacency() {
    let image = png(RgbaImage::from_pixel(16, 16, Rgba([220, 50, 42, 255])));
    let result = bake(&scene(false, true), json!([camera("photo")]), &|_| {
        image.clone()
    })
    .unwrap();
    assert_eq!(result.albedo[(255, 155)][3], 255);
    assert_eq!(result.albedo[(256, 155)][3], 0);
    assert_eq!(result.coverage_pct, 50.);
}
#[test]
fn nonfinite_camera_math_and_mask_size_are_rejected() {
    let image = png(RgbaImage::from_pixel(2, 2, Rgba([255; 4])));
    let mut c = camera("photo");
    c["eye"] = json!([3e38, 0, 0]);
    c["target"] = json!([-3e38, 0, 0]);
    let model = scene(false, false);
    assert!(bake(&model, json!([c]), &|_| image.clone()).is_err());
    let mut c = camera("photo");
    c["mask"] = json!("mask");
    let mask = png(RgbaImage::new(3, 3));
    assert!(
        bake(&model, json!([c]), &|p| if p == Path::new("mask") {
            mask.clone()
        } else {
            image.clone()
        })
        .is_err()
    );
}
#[test]
fn obj_lines_and_object_names_are_not_materials() {
    let obj = b"o Skin\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nl 1 2\nf 1/1 2/2 3/3\n";
    let path = Path::new("face.obj");
    let model = Mesh::load_with(path, None, &|_| Ok(obj.to_vec())).unwrap();
    assert_eq!(model.0.len(), 1);
    assert!(Mesh::load_with(path, Some("Skin"), &|_| Ok(obj.to_vec())).is_err());
}
#[test]
fn sparse_tiles_fill_a_long_sliver_without_a_dense_square() {
    let region = (0..4096).map(|i| i * 4097).collect::<Vec<_>>();
    let mut pyramid = pyramid::SparseBlend::new(&region, 4096);
    let mut pixels = vec![glam::Vec4::ZERO; region.len()];
    let color = Vec3::new(0.1, 0.4, 0.9);
    pixels[42] = color.extend(1e-26);
    pyramid.add(pixels);
    assert!(
        pyramid
            .finish()
            .iter()
            .all(|p| p.truncate().distance(color) < 1e-4)
    );
}

#[test]
fn cubic_alpha_overshoot_preserves_constant_gray() {
    // The two transparent outer taps have negative weights: at x=1.5
    // the filtered alpha is 1.125, not 1.
    let src = RgbaImage::from_fn(4, 2, |x, _| {
        Rgba([220, 220, 220, if x == 1 || x == 2 { 255 } else { 0 }])
    });
    let dst = extract(&src, [[0., 0.], [3., 0.], [3., 1.], [0., 1.]], 3).unwrap();
    assert_eq!(dst[(1, 1)].0, [220, 220, 220, 255]);
}

fn png_with_exif(img: &RgbaImage, orientation: u8, with_exif_header: bool) -> Vec<u8> {
    let mut tiff = Vec::new();
    if with_exif_header {
        tiff.extend_from_slice(b"Exif\0\0");
    }
    // Little-endian TIFF header + 1 IFD entry: tag 0x0112 (Orientation), SHORT (3), count 1.
    tiff.extend_from_slice(b"II\x2a\x00");
    tiff.extend_from_slice(&8u32.to_le_bytes());
    tiff.extend_from_slice(&1u16.to_le_bytes());
    tiff.extend_from_slice(&0x0112u16.to_le_bytes());
    tiff.extend_from_slice(&3u16.to_le_bytes());
    tiff.extend_from_slice(&1u32.to_le_bytes());
    tiff.extend_from_slice(&u16::from(orientation).to_le_bytes());
    tiff.extend_from_slice(&0u16.to_le_bytes());
    tiff.extend_from_slice(&0u32.to_le_bytes());

    let mut raw_png = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut raw_png, img.width(), img.height());
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().unwrap();
        writer.write_image_data(img.as_raw()).unwrap();
    }
    // Splice an eXIf chunk immediately after the IHDR chunk (8-byte sig + 25-byte IHDR = 33).
    let mut out = Vec::with_capacity(raw_png.len() + tiff.len() + 12);
    out.extend_from_slice(&raw_png[..33]);
    out.extend_from_slice(&(tiff.len() as u32).to_be_bytes());
    let chunk_start = out.len();
    out.extend_from_slice(b"eXIf");
    out.extend_from_slice(&tiff);
    let mut crc = 0xffff_ffffu32;
    for &b in &out[chunk_start..] {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xedb8_8320
            } else {
                crc >> 1
            };
        }
    }
    out.extend_from_slice(&(!crc).to_be_bytes());
    out.extend_from_slice(&raw_png[33..]);
    out
}

#[test]
fn exif_orientations_1_through_8_transform_before_extract() {
    // 4x2 asymmetric image with uniquely colored corners:
    // (0,0)=R, (3,0)=G, (0,1)=B, (3,1)=Y.
    let mut src = RgbaImage::from_pixel(4, 2, Rgba([10, 10, 10, 255]));
    let r = Rgba([255, 0, 0, 255]);
    let g = Rgba([0, 255, 0, 255]);
    let b = Rgba([0, 0, 255, 255]);
    let y = Rgba([255, 255, 0, 255]);
    src[(0, 0)] = r;
    src[(3, 0)] = g;
    src[(0, 1)] = b;
    src[(3, 1)] = y;

    // Expected (w, h, TL, TR, BL, BR) for EXIF orientation 1..=8.
    let cases = [
        (1, 4, 2, r, g, b, y),
        (2, 4, 2, g, r, y, b),
        (3, 4, 2, y, b, g, r),
        (4, 4, 2, b, y, r, g),
        (5, 2, 4, r, b, g, y),
        (6, 2, 4, b, r, y, g),
        (7, 2, 4, y, g, b, r),
        (8, 2, 4, g, y, r, b),
    ];
    for (orient, ew, eh, tl, tr, bl, br) in cases {
        for with_header in [false, true] {
            let bytes = png_with_exif(&src, orient, with_header);
            assert_eq!(dimensions(&bytes).unwrap(), (ew, eh));
            let decoded = decode_oriented(&bytes).unwrap();
            assert_eq!(decoded.exif_orientation, orient);
            assert_eq!(decoded.image.dimensions(), (ew, eh));
            assert_eq!(decoded.image[(0, 0)], tl, "orient={orient} hdr={with_header}");
            assert_eq!(decoded.image[(ew - 1, 0)], tr, "orient={orient}");
            assert_eq!(decoded.image[(0, eh - 1)], bl, "orient={orient}");
            assert_eq!(decoded.image[(ew - 1, eh - 1)], br, "orient={orient}");
        }
    }

    // Orientation=6 image: coordinates past the unrotated height (y=2..3) succeed.
    let orient6 = decode_oriented(&png_with_exif(&src, 6, false)).unwrap();
    let (patch, metrics) = extract_region(&orient6.image, Region::Box([0., 2., 1., 3.]), (4, 4), false).unwrap();
    assert_eq!(patch.dimensions(), (4, 4));
    assert!((metrics.source_span[0] - 1.0).abs() < 1e-9);
    assert!((metrics.source_span[1] - 1.0).abs() < 1e-9);
}

#[test]
fn out_of_range_box_and_quad_report_exact_dimensions_and_coords() {
    let img = RgbaImage::from_pixel(12, 8, Rgba([128, 128, 128, 255]));
    let box_err = extract_region(&img, Region::Box([0., 0., 12., 5.]), (4, 4), false)
        .unwrap_err()
        .to_string();
    assert!(box_err.contains("box outside source (12x8, valid x: 0..11, y: 0..7): x1=12"), "{box_err}");
    assert!(!box_err.contains("quad"), "{box_err}");

    let quad_err = extract_region(
        &img,
        Region::Quad([[0., 0.], [12., 0.], [12., 5.], [0., 5.]]),
        (4, 4),
        false,
    )
    .unwrap_err()
    .to_string();
    assert!(
        quad_err.contains("quad outside source (12x8, valid x: 0..11, y: 0..7): p1=(12,0), p2=(12,5)"),
        "{quad_err}"
    );

    let inv_box = extract_region(&img, Region::Box([5., 2., 3., 6.]), (4, 4), false)
        .unwrap_err()
        .to_string();
    assert!(inv_box.contains("invalid box"), "{inv_box}");
}

#[test]
fn non_square_extract_keep_aspect_tileable_delight_pbr() {
    let src = RgbaImage::from_fn(200, 80, |x, y| {
        let wave = ((x % 20) as u8) * 6;
        let row = ((y % 16) as u8) * 5;
        Rgba([140 + wave / 2, 100 + row / 2, 80, 255])
    });
    let (mut img, metrics) =
        extract_region(&src, Region::Box([10., 10., 170., 50.]), (128, 128), true).unwrap();
    assert_eq!(img.dimensions(), (128, 32));
    assert!((metrics.source_px_per_texel[0] - 160.0 / 127.0).abs() < 1e-6);
    assert!((metrics.source_px_per_texel[1] - 40.0 / 31.0).abs() < 1e-6);

    delight(&mut img, Lighting::default());
    let tm = tile_with(&mut img, PeriodHint::Auto);
    assert!((0.0..=1.0).contains(&tm.seam_mae));
    assert!((0.4..=1.0).contains(&tm.span_scale[0]));
    assert!((0.4..=1.0).contains(&tm.span_scale[1]));
    for x in 0..img.width() {
        assert_eq!(img[(x, 0)], img[(x, img.height() - 1)]);
    }
    for y in 0..img.height() {
        assert_eq!(img[(0, y)], img[(img.width() - 1, y)]);
    }
    let maps = png_maps(&img, None, true, true).unwrap();
    assert_eq!(maps.len(), 5);
    for (_, bytes) in &maps {
        assert_eq!(dimensions(bytes).unwrap(), (128, 32));
    }

    let (rect, _) =
        extract_region(&src, Region::Box([10., 10., 170., 50.]), (96, 48), false).unwrap();
    assert_eq!(rect.dimensions(), (96, 48));
}

#[test]
fn delight_avoids_crevice_halos_and_preserves_chromaticity_on_structured_surface() {
    // Terracotta tiles (period 32px) with deep dark overlap crevices + macro gradient.
    let srgb = |v: f64| -> u8 {
        let v = v.clamp(0.0, 1.0);
        let s = if v <= 0.0031308 {
            12.92 * v
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        };
        (s * 255.0).round() as u8
    };
    let linear = |u: u8| -> f64 {
        let s = f64::from(u) / 255.0;
        if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };
    let mut img = RgbaImage::from_fn(256, 256, |x, y| {
        let grad = 0.55 + 0.65 * (x as f64 / 255.0);
        let in_crevice = (x % 32) < 5 || (y % 48) < 5;
        let base = if in_crevice { 0.04 } else { 0.50 };
        let r = base * grad;
        Rgba([srgb(r), srgb(0.50 * r), srgb(0.32 * r), 255])
    });
    let left_before = linear(img[(16, 24)][0]);
    let right_before = linear(img[(240, 24)][0]);
    let grad_before = (right_before - left_before).abs();

    delight(&mut img, Lighting::default());

    let left_after = linear(img[(16, 24)][0]);
    let right_after = linear(img[(240, 24)][0]);
    assert!(
        (right_after - left_after).abs() < 0.30 * grad_before,
        "macro gradient should flatten"
    );

    // Check bright tile pixels right next to crevices (x % 32 == 5) vs tile centers (x % 32 == 18).
    let mut max_rim_delta = 0i32;
    for y in [24u32, 72, 120, 168, 216] {
        for tx in 1..7u32 {
            let rim = img[(tx * 32 + 5, y)];
            let mid = img[(tx * 32 + 18, y)];
            max_rim_delta = max_rim_delta.max((rim[0] as i32 - mid[0] as i32).abs());
            // Chromaticity must stay faithful on bright tiles (zero color fringe).
            let r = linear(rim[0]);
            assert!((linear(rim[1]) / r - 0.50).abs() < 0.02);
            assert!((linear(rim[2]) / r - 0.32).abs() < 0.02);
        }
    }
    assert!(max_rim_delta <= 4, "crevice rim halo delta too large: {max_rim_delta}");
}

#[test]
fn period_aware_tiling_aligns_periodic_lattice() {
    // 256x256 image with exact lattice period 40x32 (0.8*256=205 is out of phase with 40).
    let mk = || {
        RgbaImage::from_fn(256, 256, |x, y| {
            let px = x % 40;
            let py = y % 32;
            if px < 4 || py < 4 {
                Rgba([45, 30, 25, 255])
            } else {
                Rgba([
                    170 + ((px * 2) as u8).min(60),
                    110 + (py as u8) * 2,
                    85,
                    255,
                ])
            }
        })
    };
    let mut auto_img = mk();
    let auto_tm = tile_with(&mut auto_img, PeriodHint::Auto);
    assert!(auto_tm.seam_mae < 0.02, "expected low auto seam_mae, got {}", auto_tm.seam_mae);

    let mut hint_img = mk();
    let hint_tm = tile_with(&mut hint_img, PeriodHint::Fixed([40.0, 32.0]));
    assert!(hint_tm.seam_mae < 0.02, "expected low hinted seam_mae, got {}", hint_tm.seam_mae);
    assert!((hint_tm.span_scale[0] - 200.0 / 256.0).abs() < 0.02);
    assert!((hint_tm.span_scale[1] - 192.0 / 256.0).abs() < 0.02);
    for x in 0..256 {
        assert_eq!(hint_img[(x, 0)], hint_img[(x, 255)]);
    }
    for y in 0..256 {
        assert_eq!(hint_img[(0, y)], hint_img[(255, y)]);
    }
}

#[test]
fn mean_srgb_ignores_transparent_pixels() {
    let img = RgbaImage::from_fn(4, 2, |x, _| {
        if x < 2 {
            Rgba([255, 0, 0, 0])
        } else {
            Rgba([51, 102, 204, 255])
        }
    });
    let m = mean_srgb(&img);
    assert!((m[0] - 0.2).abs() < 1e-9);
    assert!((m[1] - 0.4).abs() < 1e-9);
    assert!((m[2] - 0.8).abs() < 1e-9);
}