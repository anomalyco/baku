//! Emit evaluated polygons for the differential surface comparator.
//! `cargo run --release -p ba-geonodes-gpu --example fixture -- lbs out.obj`
#[path = "common/surface.rs"]
mod surface;
use ba_geonodes_gpu::*;
use std::{
    env,
    fs::File,
    io::{BufWriter, Write},
    time::Instant,
};

#[path = "common/rig.rs"]
mod rig;
fn fixture(e: &Engine, name: &str) -> Result<Mesh> {
    let cube = |size: f32| {
        MeshPrimitive::Cube {
            size: Vec3::splat(size),
        }
        .build(e)
    };
    let plane = |n| {
        MeshPrimitive::Grid {
            vertices: [n, n],
            size: Vec2::splat(2.),
        }
        .build(e)
    };
    match name {
        "lbs" | "dqs" | "lbs200" | "dqs200" => {
            let (base, skin) = rig::rig(e, name.ends_with("200"), name.starts_with("dqs"))?;
            skin.apply(e, &base)
        }
        "subsurf" => Subsurf {
            simple: false,
            levels: 3,
        }
        .apply(e, &cube(2.)?),
        "array" => Array {
            count: 100,
            constant: Vec3::ZERO,
            relative: Vec3::X,
            object: Mat4::IDENTITY,
            merge: None,
        }
        .apply(e, &cube(2.)?),
        "mirror" => {
            let input = transform(e, &plane(2)?, Mat4::from_translation(Vec3::X * 2.))?;
            let mirrored = Mirror {
                axes: [true, false, false],
                bisect: false,
                merge: None,
            }
            .apply(e, &input)?;
            Solidify {
                thickness: 0.1,
                offset: -1.,
                rim: true,
            }
            .apply(e, &mirrored)
        }
        "scatter" | "scatter100" | "noise" => {
            let displaced = if name != "noise" {
                surface::surface(e, &plane(32)?)?
            } else {
                Displace {
                    texture: Texture::Noise {
                        scale: 2.,
                        detail: 2,
                        roughness: 0.5,
                    },
                    strength: 0.5,
                    midlevel: 0.5,
                    direction: Direction::Z,
                }
                .apply(e, &plane(32)?)?
            };
            if name == "noise" {
                return Ok(displaced);
            }
            let (capacity, density) = if name == "scatter" {
                (50_000, 11_405.020_5)
            } else {
                (100_000, 22_822.213)
            };
            let batch = scatter_density(e, &displaced, density, 0, capacity)?;
            let output = realize(
                e,
                &instance_on_points(e, &batch.points, &cube(0.1)?, Mat4::IDENTITY)?,
            )?;
            batch.check_count(e)?;
            Ok(output)
        }
        _ => bail!("unknown fixture {name}"),
    }
}
fn main() -> Result<()> {
    let mut args = env::args().skip(1);
    let name = args
        .next()
        .ok_or_else(|| anyhow!("expected fixture name"))?;
    let path = args.next().ok_or_else(|| anyhow!("expected OBJ file"))?;
    let engine = Engine::gpu()?;
    let start = Instant::now();
    let mesh = fixture(&engine, &name)?;
    engine.wait()?;
    eprintln!(
        "{} {name} cold {:.3} ms",
        engine.adapter_name(),
        start.elapsed().as_secs_f64() * 1e3
    );
    let mut out = BufWriter::new(File::create(path)?);
    for v in engine.download(&mesh.positions)? {
        writeln!(out, "v {} {} {}", v.x, v.y, v.z)?;
    }
    for face in mesh.topology.faces() {
        write!(out, "f")?;
        for i in face {
            write!(out, " {}", i + 1)?;
        }
        writeln!(out)?;
    }
    out.flush()?;
    Ok(())
}
