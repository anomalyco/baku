//! Opt-in so workspace tests can run without an adapter. Run `cargo test
//! -p ba-bake-gpu --test analytic -- --ignored` on a Metal/Vulkan/DX12 host.
use ba_bake_gpu::{Corner, Format, Map, Settings, Triangle, bake};
use glam::{Vec3, Vec3Swizzles};

fn quad(center: Vec3, a: Vec3, b: Vec3) -> [Triangle; 2] {
    let normal = a.cross(b).normalize().to_array();
    let vertex = |x: f32, y: f32| Corner {
        position: (center + x * a + y * b).into(),
        normal,
        uv: [x * 0.5 + 0.5, y * 0.5 + 0.5],
        color: [0.1, 0.4, 0.7],
    };
    let corners = [
        vertex(-1., -1.),
        vertex(1., -1.),
        vertex(1., 1.),
        vertex(-1., 1.),
    ];
    [[0, 1, 2], [0, 2, 3]].map(|ids| Triangle {
        corners: ids.map(|i| corners[i]),
        material: 0x432123,
    })
}

#[test]
#[ignore = "requires a GPU"]
fn visibility_and_thickness() -> anyhow::Result<()> {
    let low = quad(Vec3::ZERO, Vec3::X, Vec3::Y);
    let settings = Settings {
        resolution: 23,
        maps: vec![
            Map::Normal,
            Map::Ao,
            Map::Thickness,
            Map::MaterialId,
            Map::VertexColor,
        ],
        ao_distance: 8.,
        format: Format::Exr32,
        margin_px: 0,
        ..Default::default()
    };
    // Odd resolutions need four alignment bytes before the 16 query
    // timestamps of a 64-pixel margin. Keep only one active UV tile.
    let mut tiny = low;
    for c in tiny.iter_mut().flat_map(|t| &mut t.corners) {
        c.uv = c.uv.map(|x| x * 0.01);
    }
    let padded = bake(
        &tiny,
        None,
        None,
        &Settings {
            resolution: 33,
            margin_px: 64,
            ..Default::default()
        },
    )?;
    assert!(padded.pixel(Map::Normal, 32, 32).is_some());
    let sky = bake(&low, None, None, &settings)?;
    eprintln!("{}", sky.metrics.adapter);
    assert_eq!(sky.metrics.covered, 23 * 23);
    for y in 0..23 {
        for x in 0..23 {
            assert_eq!(sky.pixel(Map::Ao, x, y), Some([1.; 3]));
            assert!(
                Vec3::from(sky.pixel(Map::Normal, x, y).unwrap()).distance(Vec3::new(0.5, 0.5, 1.))
                    < 1e-6
            );
        }
    }
    let mut high = low.to_vec();
    for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
        let u = axis.yzx();
        let v = axis.zxy();
        for sign in [-1., 1.] {
            high.extend(quad(axis * sign, u, v));
        }
    }
    let closed = bake(&low, Some(&high), None, &settings)?;
    assert_eq!(closed.pixel(Map::Ao, 11, 11), Some([0.; 3]));
    assert!((closed.pixel(Map::Thickness, 11, 11).unwrap()[0] - 0.125).abs() < 1e-5);
    assert_eq!(
        closed
            .pixel(Map::MaterialId, 11, 11)
            .unwrap()
            .map(|v| (v * 255.).round() as u8),
        [0x23, 0x21, 0x43]
    );
    assert!(
        Vec3::from(closed.pixel(Map::VertexColor, 11, 11).unwrap())
            .distance(Vec3::new(0.1, 0.4, 0.7))
            < 1e-5
    );
    Ok(())
}

#[test]
#[ignore = "requires a GPU"]
fn mirrored_ramp_and_encoding() -> anyhow::Result<()> {
    let mut low = quad(Vec3::ZERO, Vec3::X, Vec3::Y);
    let high = quad(Vec3::ZERO, Vec3::new(2., 0., 0.2), Vec3::new(0., 2., -0.4));
    let cage = quad(Vec3::Z * 0.5, Vec3::X, Vec3::Y);
    let dir = tempfile::tempdir()?;
    for mirror in [false, true] {
        if mirror {
            for t in &mut low {
                for c in &mut t.corners {
                    c.uv[0] = 1. - c.uv[0];
                }
            }
        }
        for directx in [false, true] {
            for (aa, format) in [(1, Format::Png8), (2, Format::Png16), (4, Format::Exr32)] {
                let settings = Settings {
                    resolution: 32,
                    maps: vec![Map::Normal, Map::Height],
                    format,
                    directx,
                    aa,
                    max_ray_distance: 0.5,
                    ..Default::default()
                };
                let img = bake(&low, Some(&high), Some(&cage), &settings)?;
                let mut worst = 0f32;
                for y in 0..32 {
                    for x in 0..32 {
                        let mut n = Vec3::from(img.pixel(Map::Normal, x, y).unwrap()) * 2. - 1.;
                        if mirror {
                            n.x = -n.x;
                        }
                        if directx {
                            n.y = -n.y;
                        }
                        let expected = Vec3::from(high[0].corners[0].normal);
                        worst = worst.max(n.angle_between(expected).to_degrees());
                        let u = (x as f32 + 0.5) / 16. - 1.;
                        let v = 1. - (y as f32 + 0.5) / 16.;
                        let h = 0.1 * (if mirror { -u } else { u }) - 0.2 * v;
                        let encoded = if format == Format::Exr32 { h } else { 0.5 + h };
                        let tol = if format == Format::Png8 {
                            0.002
                        } else {
                            0.00002
                        };
                        assert!((img.pixel(Map::Height, x, y).unwrap()[0] - encoded).abs() < tol);
                    }
                }
                eprintln!("{format:?} mirror={mirror} directx={directx}: worst {worst:.5} degrees");
                assert!(worst < 0.5);
                let paths: Vec<_> = settings
                    .maps
                    .iter()
                    .map(|m| {
                        dir.path()
                            .join(format!("{}.{}", m.name(), format.extension()))
                    })
                    .collect();
                img.write(&paths)?;
                if format == Format::Exr32 {
                    let meta = exr::prelude::MetaData::read_from_file(&paths[1], false)?;
                    assert!(
                        meta.headers[0]
                            .channels
                            .list
                            .iter()
                            .all(|c| c.sample_type == exr::prelude::SampleType::F32)
                    );
                } else {
                    let decoder =
                        png::Decoder::new(std::io::BufReader::new(std::fs::File::open(&paths[0])?));
                    let info = decoder.read_info()?;
                    assert_eq!(
                        info.info().bit_depth,
                        if format == Format::Png8 {
                            png::BitDepth::Eight
                        } else {
                            png::BitDepth::Sixteen
                        }
                    );
                }
            }
        }
    }
    Ok(())
}
