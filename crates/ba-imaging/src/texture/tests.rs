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
