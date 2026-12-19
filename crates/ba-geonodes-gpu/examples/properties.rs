//! Batch runner for the independent Tear workspace (see pbt_geonodes_gpu.rs).
use ba_geonodes_gpu::*;
use std::collections::HashMap;

fn check_mesh(e: &Engine, m: &Mesh, closed: bool) -> Result<()> {
    m.validate()?;
    for stream in [&m.positions, &m.normals] {
        ensure!(
            e.download(stream)?.iter().all(|v| v.is_finite()),
            "non-finite attribute"
        );
    }
    let mut edges = HashMap::new();
    for face in m.topology.faces() {
        for (&a, &b) in face.iter().zip(face.iter().cycle().skip(1)) {
            ensure!(
                a != b && edges.insert((a, b), ()).is_none(),
                "degenerate or inconsistent winding"
            );
        }
    }
    if closed {
        ensure!(
            !edges.is_empty() && edges.keys().all(|&(a, b)| edges.contains_key(&(b, a))),
            "open boundary"
        );
    }
    Ok(())
}

fn run(mode: &str, seed: u64, e: &Engine) -> Result<()> {
    let cpu = Engine::cpu();
    let range = |i: u32| ((seed.rotate_left(i) & 65535) as f32) / 65535.;
    let size = Vec3::new(1. + range(0), 1. + range(16), 1. + range(32));
    let cube = MeshPrimitive::Cube { size }.build(&cpu)?;
    let level = 1 + seed as u32 % 3;
    let sub = Subsurf {
        levels: level,
        simple: false,
    };
    let shell = Solidify {
        thickness: 0.05 + range(9) * 0.15,
        offset: 2. * range(3) - 1.,
        rim: true,
    };
    let mirror = Mirror {
        axes: [true, seed & 1 != 0, seed & 2 != 0],
        bisect: false,
        merge: None,
    };
    match mode {
        "parity" => {
            let stack = [
                Modifier::Subsurf(sub),
                Modifier::Displace(Displace {
                    texture: Texture::Noise {
                        scale: 1. + range(32),
                        detail: 2,
                        roughness: 0.5,
                    },
                    strength: 0.05,
                    midlevel: 0.5,
                    direction: Direction::Normal,
                }),
                Modifier::Mirror(mirror),
            ];
            let a = evaluate_stack(&cpu, &cube, &stack)?;
            let b = evaluate_stack(e, &cube, &stack)?;
            ensure!(
                a.topology == b.topology
                    && a.indices.cpu()? == e.download(&b.indices)?
                    && a.face_offsets.cpu()? == e.download(&b.face_offsets)?,
                "topology mismatch"
            );
            for (x, y) in [(&a.positions, &b.positions), (&a.normals, &b.normals)] {
                let data = e.download(y)?;
                ensure!(x.len() == data.len(), "stream length");
                for (i, (&u, v)) in x.cpu()?.iter().zip(data).enumerate() {
                    ensure!(
                        v.is_finite() && u.is_finite() && (u - v).abs().max_element() < 1e-4,
                        "vertex {i}: {u:?} vs {v:?}"
                    );
                }
            }
        }
        "manifold" => {
            let m = cube.resident(e)?;
            check_mesh(e, &sub.apply(e, &m)?, true)?;
            check_mesh(e, &mirror.apply(e, &m)?, true)?;
            check_mesh(e, &shell.apply(e, &m)?, true)?;
            let grid = MeshPrimitive::Grid {
                vertices: [2 + seed as u32 % 7, 3 + seed as u32 % 5],
                size: size.truncate(),
            }
            .build(e)?;
            check_mesh(e, &shell.apply(e, &grid)?, true)?;
            let joined = join(
                e,
                &[
                    m.clone(),
                    transform(e, &m, Mat4::from_translation(Vec3::X * range(15) * 0.01))?,
                ],
            )?;
            let merged = merge_by_distance(e, &joined, 0.011)?;
            ensure!(
                merged.vertex_count() == m.vertex_count()
                    && merged.vertex_count() <= joined.vertex_count(),
                "weld failed"
            );
            merged.validate()?;
        }
        "dag" => {
            let count = 1 + seed as u32 % 127;
            let op = DistributePoints {
                count,
                seed: seed as u32,
                min_distance: 0.,
            };
            let m = cube.resident(e)?;
            let x = op.apply(e, &m)?;
            let y = op.apply(e, &m)?;
            ensure!(
                x.vertex_count() == count as usize
                    && e.download(&x.positions)? == e.download(&y.positions)?,
                "unstable scatter"
            );
            let n = 2 + seed as usize % 40;
            let mut graph = NodeGraph {
                nodes: (0..n)
                    .map(|i| Node::SetMaterial {
                        input: (i + 1) % n,
                        material: 1,
                    })
                    .collect(),
                output: 0,
            };
            ensure!(graph.evaluate(e).is_err(), "accepted cycle");
            graph.nodes[n - 1] = Node::SetMaterial {
                input: n + 1,
                material: 1,
            };
            ensure!(graph.evaluate(e).is_err(), "accepted invalid link");
            graph.nodes[n - 1] = Node::Input(m);
            graph.nodes[0] = Node::RealizeInstances { input: 1 };
            ensure!(graph.evaluate(e).is_err(), "accepted wrong socket type");
        }
        _ => bail!("expected parity, manifold or dag"),
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mode = args.next().ok_or_else(|| anyhow!("missing property"))?;
    let e = Engine::auto();
    let mut count = 0;
    for arg in args {
        let seed = arg.parse()?;
        run(&mode, seed, &e).map_err(|err| anyhow!("{mode} seed {seed}: {err}"))?;
        count += 1;
    }
    ensure!(count > 0, "no seeds supplied");
    println!("ok {mode}: {count} ({})", e.adapter_name());
    Ok(())
}
