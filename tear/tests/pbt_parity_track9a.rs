//! Native library tests run inside the cage evaluator. Every case builds
//! its own polygon cage and compares the native result with an independent
//! brute-force model of the Blender 5.3 rule it implements.
#![allow(unexpected_cfgs)]
#[cfg(not(feature = "standalone-mbt"))]
#[test]
fn parity_track9a() {
    assert!(
        std::process::Command::new(env!("CARGO"))
            .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/.."))
            .args([
                "test",
                "--locked",
                "--release",
                "-p",
                "ba-core",
                "--lib",
                "pbt_parity_track9a"
            ])
            .status()
            .unwrap()
            .success()
    );
}

#[cfg(feature = "standalone-mbt")]
mod cases {
    use super::super::*;
    use ba_geonodes_gpu::{Axis, FieldExpr};
    use glam::Vec3;
    const TRIALS: usize = 1024;
    const DATA: &[u8] = include_bytes!("../../blood/ba-blend/testdata/geometry.blend");

    fn rng(seed: usize) -> impl FnMut() -> u32 {
        let mut s = (seed as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 32) as u32
        }
    }

    fn unit(next: &mut impl FnMut() -> u32) -> f32 {
        (next() % 4096) as f32 / 4096.
    }

    // Row-major quads with counter-clockwise corners seen from +Z.
    fn grid(w: usize, h: usize, mut z: impl FnMut() -> f32) -> Result<Mesh> {
        let mut mesh = Mesh {
            face_offsets: vec![0],
            ..Mesh::default()
        };
        for y in 0..=h {
            for x in 0..=w {
                mesh.positions.push([x as f32, y as f32, z()]);
            }
        }
        for y in 0..h {
            for x in 0..w {
                let a = (y * (w + 1) + x) as i32;
                let up = w as i32 + 1;
                mesh.corner_verts.extend([a, a + 1, a + up + 1, a + up]);
                mesh.face_offsets.push(mesh.corner_verts.len() as i32);
            }
        }
        stack_geometry::edges(&mut mesh)?;
        Ok(mesh)
    }

    fn prev(c: usize) -> usize {
        c / 4 * 4 + (c + 3) % 4
    }

    fn next_corner(c: usize) -> usize {
        c / 4 * 4 + (c + 1) % 4
    }

    // Number the corner fans around every vertex of a quad cage. Two
    // corners join when their faces share an edge at the vertex that
    // `joined` accepts. Fans are ranked by their first corner.
    fn fans(mesh: &Mesh, joined: impl Fn(usize, usize, usize) -> bool) -> (Vec<usize>, Vec<usize>) {
        let mut corners = vec![Vec::new(); mesh.positions.len()];
        for (c, &v) in mesh.corner_verts.iter().enumerate() {
            corners[v as usize].push(c);
        }
        let mut fan = vec![0; mesh.corner_verts.len()];
        let mut count = vec![0; mesh.positions.len()];
        for (v, list) in corners.iter().enumerate() {
            let mut label: Vec<usize> = (0..list.len()).collect();
            loop {
                let mut changed = false;
                for a in 0..list.len() {
                    for b in 0..list.len() {
                        let around = |c: usize| [mesh.corner_edges[c], mesh.corner_edges[prev(c)]];
                        if label[a] != label[b]
                            && around(list[a]).iter().any(|e| {
                                around(list[b]).contains(e)
                                    && joined(*e as usize, list[a] / 4, list[b] / 4)
                            })
                        {
                            let (lo, hi) = (label[a].min(label[b]), label[a].max(label[b]));
                            for l in &mut label {
                                if *l == hi {
                                    *l = lo;
                                }
                            }
                            changed = true;
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
            let mut order = Vec::new();
            for &l in &label {
                if !order.contains(&l) {
                    order.push(l);
                }
            }
            count[v] = order.len();
            for (k, &c) in list.iter().enumerate() {
                fan[c] = order.iter().position(|&l| l == label[k]).unwrap();
            }
        }
        (fan, count)
    }

    // Blender 5.3.1 Edge Split results for `grid(w, h)` with the listed
    // edges marked sharp: every face's vertices after the split.
    const BLENDER_SPLITS: &[(usize, usize, &[usize], &[i32])] = &[
        (2, 1, &[0, 1, 2, 3, 6], &[0, 6, 7, 3, 1, 2, 5, 4]),
        (
            3,
            1,
            &[0, 3, 4, 5, 6, 7, 8],
            &[0, 1, 5, 4, 1, 8, 9, 5, 2, 3, 7, 6],
        ),
        (
            4,
            1,
            &[1, 2, 3, 6, 8],
            &[0, 10, 11, 5, 1, 2, 7, 6, 2, 12, 13, 7, 3, 4, 9, 8],
        ),
        (
            2,
            2,
            &[0, 1, 2, 4, 5, 8, 11],
            &[0, 9, 10, 11, 1, 2, 5, 4, 3, 4, 7, 6, 4, 5, 8, 7],
        ),
        (
            1,
            4,
            &[0, 1, 4, 5, 7, 8, 9, 12],
            &[0, 1, 3, 2, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 9, 8],
        ),
        (3, 1, &[5, 9], &[0, 1, 5, 4, 1, 8, 9, 5, 2, 3, 7, 6]),
        (
            3,
            2,
            &[1, 2, 5, 7, 8, 10, 15],
            &[
                0, 12, 13, 15, 1, 16, 6, 14, 2, 3, 7, 6, 4, 5, 17, 8, 14, 6, 10, 9, 6, 7, 11, 10,
            ],
        ),
        (
            2,
            3,
            &[3, 5, 6, 7, 8, 10, 11, 12],
            &[
                0, 1, 13, 3, 1, 2, 12, 13, 3, 13, 14, 17, 4, 5, 18, 15, 6, 16, 19, 9, 7, 8, 11, 10,
            ],
        ),
        (
            1,
            4,
            &[0, 3, 4, 8, 11],
            &[0, 1, 3, 2, 2, 3, 5, 4, 4, 5, 10, 11, 6, 7, 9, 8],
        ),
        (2, 1, &[0, 1, 3, 4], &[0, 6, 7, 3, 1, 2, 5, 4]),
        (1, 2, &[0, 2, 5, 6], &[0, 1, 6, 7, 2, 3, 5, 4]),
        (
            2,
            2,
            &[1, 3, 4, 5, 6, 8, 9, 11],
            &[0, 9, 10, 3, 1, 2, 11, 4, 3, 10, 7, 6, 10, 5, 8, 7],
        ),
        (
            3,
            2,
            &[0, 2, 7, 11, 14, 15, 16],
            &[
                0, 1, 5, 12, 1, 2, 6, 5, 2, 3, 7, 6, 4, 5, 9, 8, 5, 6, 10, 9, 6, 7, 11, 10,
            ],
        ),
        (
            1,
            3,
            &[3, 4, 5, 8, 9],
            &[0, 1, 3, 2, 2, 3, 8, 9, 4, 5, 7, 6],
        ),
        (
            4,
            1,
            &[1, 2, 5, 6, 7, 12],
            &[0, 10, 11, 5, 1, 12, 13, 6, 2, 3, 8, 7, 3, 4, 9, 8],
        ),
        (
            2,
            3,
            &[1, 2, 3, 4, 5, 7, 8, 10, 11, 13, 14, 15, 16],
            &[
                0, 12, 13, 15, 1, 2, 5, 14, 3, 4, 16, 18, 14, 5, 19, 17, 6, 7, 10, 9, 7, 8, 11, 10,
            ],
        ),
        (
            4,
            1,
            &[0, 1, 3, 4, 8, 9, 11],
            &[0, 10, 11, 5, 1, 2, 7, 6, 2, 12, 13, 7, 3, 4, 9, 8],
        ),
        (1, 2, &[0, 2, 3, 5], &[0, 1, 6, 7, 2, 3, 5, 4]),
    ];

    // A plain-list model of BM_mesh_edgesplit on a quad cage: radial
    // cycles, disk cycles and vertex fans as Blender walks them. A new
    // edge is numbered after the originals, in creation order.
    fn edge_split_model(mesh: &Mesh) -> (Vec<i32>, usize) {
        let corners = mesh.corner_verts.len();
        let mut verts = mesh.corner_verts.clone();
        let mut holder: Vec<usize> = mesh.corner_edges.iter().map(|&e| e as usize).collect();
        let mut loops = vec![Vec::new(); mesh.edges.len()];
        for c in 0..corners {
            loops[holder[c]].push(c);
        }
        // The authored edge each edge copies its end points and tag from.
        let mut source: Vec<usize> = (0..mesh.edges.len()).collect();
        let ends = |loops: &[Vec<usize>], verts: &[i32], edge: usize, v: i32| {
            let c = loops[edge][0];
            if mesh.corner_verts[c] == v {
                [verts[c], verts[next_corner(c)]]
            } else {
                [verts[next_corner(c)], verts[c]]
            }
        };
        let mut pending = vec![false; mesh.positions.len()];
        for (e, edge) in mesh.edges.iter().enumerate() {
            if mesh.sharp_edge[e] {
                pending[edge[0] as usize] = true;
                pending[edge[1] as usize] = true;
            }
        }
        let mut total = mesh.positions.len();
        for e in 0..mesh.edges.len() {
            for v in mesh.edges[e] {
                if !mesh.sharp_edge[e] || !std::mem::take(&mut pending[v as usize]) {
                    continue;
                }
                let mut lists = Vec::new();
                for j in 0..loops.len() {
                    let from = source[j];
                    if !mesh.edges[from].contains(&v)
                        || !mesh.sharp_edge[from]
                        || loops[j].len() < 2
                    {
                        continue;
                    }
                    let mut list = vec![j];
                    while loops[j].len() >= 2 {
                        let moved = loops[j].pop().unwrap();
                        loops[j].rotate_left(1);
                        holder[moved] = loops.len();
                        list.insert(1, loops.len());
                        loops.push(vec![moved]);
                        source.push(from);
                    }
                    lists.push(list);
                }
                lists.reverse();
                let mut left: Vec<usize> = (0..corners)
                    .filter(|&c| mesh.corner_verts[c] == v)
                    .collect();
                loop {
                    // The fan around the first edge still on the vertex.
                    let first = left.iter().map(|&c| holder[c].min(holder[prev(c)])).min();
                    let mut edges = vec![first.unwrap()];
                    let mut fan = Vec::new();
                    loop {
                        let before = fan.len();
                        left.retain(|&c| {
                            let hit =
                                edges.contains(&holder[c]) || edges.contains(&holder[prev(c)]);
                            if hit {
                                fan.push(c);
                                edges.extend([holder[c], holder[prev(c)]]);
                            }
                            !hit
                        });
                        if fan.len() == before {
                            break;
                        }
                    }
                    if left.is_empty() {
                        break;
                    }
                    for c in fan {
                        verts[c] = total as i32;
                    }
                    total += 1;
                }
                for mut list in lists {
                    let mut keep = 0;
                    while keep + 1 < list.len() {
                        let mut other = keep + 1;
                        while other < list.len() {
                            let (a, b) = (list[keep], list[other]);
                            if ends(&loops, &verts, a, v) == ends(&loops, &verts, b, v) {
                                for c in std::mem::take(&mut loops[b]) {
                                    holder[c] = a;
                                    loops[a].push(c);
                                }
                                list.remove(other);
                            } else {
                                other += 1;
                            }
                        }
                        keep += 1;
                    }
                }
            }
        }
        (verts, total)
    }

    #[test]
    fn pc46_edge_split_matches_the_bmesh_walk() -> Result<()> {
        let split = |mesh: &Mesh| {
            deform::split_edges(
                &deform::EdgeSplit {
                    from_angle: false,
                    from_flag: true,
                    split_angle: 0.,
                },
                mesh,
            )
            .context("edge split")
        };
        for &(w, h, sharp, faces) in BLENDER_SPLITS {
            let mut mesh = grid(w, h, || 0.)?;
            mesh.sharp_edge = vec![false; mesh.edges.len()];
            for &edge in sharp {
                mesh.sharp_edge[edge] = true;
            }
            assert_eq!(edge_split_model(&mesh).0, faces, "model {w}x{h} {sharp:?}");
            assert_eq!(
                split(&mesh)?.corner_verts,
                faces,
                "native {w}x{h} {sharp:?}"
            );
        }
        // Three faces on edge 0. Two of them stay joined at its first vertex,
        // so the edge that carries both is separated again at the second.
        let fin = Mesh {
            positions: vec![
                [0., 0., 0.],
                [1., 0., 0.],
                [1., 1., 0.],
                [0., 1., 0.],
                [1., 1., 0.1],
                [0.5, -1., 0.],
            ],
            edges: vec![
                [0, 1],
                [1, 2],
                [2, 3],
                [3, 0],
                [1, 5],
                [5, 0],
                [1, 4],
                [4, 3],
            ],
            corner_verts: vec![0, 1, 2, 3, 0, 1, 5, 1, 0, 3, 4],
            corner_edges: vec![0, 1, 2, 3, 0, 4, 5, 0, 3, 7, 6],
            face_offsets: vec![0, 4, 7, 11],
            sharp_edge: vec![true, false, false, false, false, false, false, false],
            ..Mesh::default()
        };
        let out = split(&fin)?;
        assert_eq!(out.corner_verts, [0, 8, 2, 3, 6, 7, 5, 1, 0, 3, 4]);
        assert_eq!(out.positions.len(), 9);
        for i in 0..TRIALS {
            let mut next = rng(i);
            let mut mesh = grid(1 + i % 4, 1 + (i / 4) % 4, || unit(&mut next))?;
            if i % 8 == 7 {
                // A second face over an existing one puts three loops on
                // its interior edges.
                let twin = 4 * (next() as usize % mesh.face_count());
                for k in 0..4 {
                    mesh.corner_verts.push(mesh.corner_verts[twin + k]);
                    mesh.corner_edges.push(mesh.corner_edges[twin + k]);
                }
                mesh.face_offsets.push(mesh.corner_verts.len() as i32);
            }
            mesh.sharp_edge = (0..mesh.edges.len())
                .map(|_| next().is_multiple_of(3))
                .collect();
            let out = split(&mesh)?;
            let n = mesh.positions.len();
            let (expected, total) = edge_split_model(&mesh);
            assert_eq!(out.corner_verts, expected, "trial {i}");
            assert_eq!(out.positions.len(), total);
            assert_eq!(&out.positions[..n], &mesh.positions[..]);
            assert_eq!(out.face_offsets, mesh.face_offsets);
            // The original edges keep their slots and their flags.
            assert_eq!(&out.sharp_edge[..mesh.edges.len()], &mesh.sharp_edge[..]);
            for (c, &v) in mesh.corner_verts.iter().enumerate() {
                let id = out.corner_verts[c] as usize;
                assert_eq!(out.positions[id], mesh.positions[v as usize]);
                let [a, b] = out.edges[out.corner_edges[c] as usize];
                let (p, q) = (out.corner_verts[c], out.corner_verts[next_corner(c)]);
                assert!((a, b) == (p, q) || (a, b) == (q, p));
                // A corner leaves its edge only when that edge was split.
                let edge = mesh.corner_edges[c] as usize;
                assert!(out.corner_edges[c] as usize == edge || mesh.sharp_edge[edge]);
            }
        }
        Ok(())
    }
    #[test]
    fn pc47_solidify_edge_domain_for_subdivision() -> Result<()> {
        for i in 0..TRIALS {
            let mut next = rng(i);
            let (w, h) = (1 + i % 4, 1 + (i / 4) % 4);
            let mut mesh = grid(w, h, || 0.1 * unit(&mut next))?;
            mesh.material_indices = (0..w * h).map(|_| (next() % 3) as i32).collect();
            mesh.sharp_face = (0..w * h).map(|_| next().is_multiple_of(2)).collect();
            mesh.uvs = (0..4 * w * h)
                .map(|_| [unit(&mut next), unit(&mut next)])
                .collect();
            let op = Solidify {
                thickness: 0.05 + 0.2 * unit(&mut next),
                offset: 2. * unit(&mut next) - 1.,
                rim: true,
            };
            let mut shell = evaluate(
                &mesh,
                &[Step::Geometry(Modifier::Solidify(op), None)],
                &mut (1 << 20),
            )?;
            shell_order::restore(&mesh, &mut shell).context("shell edge domain")?;
            let n = mesh.positions.len() as i32;
            let (edges, faces) = (mesh.edges.len(), w * h);
            let border = 2 * (w + h);
            assert_eq!(shell.edges.len(), 2 * edges + border);
            assert_eq!(shell.face_count(), 2 * faces + border);
            for (e, &[a, b]) in mesh.edges.iter().enumerate() {
                assert_eq!(shell.edges[e], [a, b]);
                assert_eq!(shell.edges[edges + e], [a + n, b + n]);
            }
            let rim = &shell.edges[2 * edges..];
            assert!(rim.windows(2).all(|p| p[0][0] < p[1][0]));
            for &[a, b] in rim {
                let (x, y) = (a as usize % (w + 1), a as usize / (w + 1));
                assert!(b == a + n && (x == 0 || x == w || y == 0 || y == h));
            }
            for f in 0..faces {
                let src = mesh.face_verts(f).unwrap();
                assert_eq!(shell.face_verts(f).unwrap(), src);
                let back = shell.face_verts(faces + f).unwrap();
                for j in 0..4 {
                    assert_eq!(back[j], src[(4 - j) % 4] + n);
                    assert_eq!(
                        shell.uvs[4 * (faces + f) + j],
                        mesh.uvs[4 * f + (4 - j) % 4]
                    );
                }
                assert_eq!(shell.material_indices[faces + f], mesh.material_indices[f]);
                assert_eq!(shell.sharp_face[faces + f], mesh.sharp_face[f]);
            }
            let mut last = -1;
            for f in 2 * faces..shell.face_count() {
                let &[b, a, c, d] = shell.face_verts(f).unwrap() else {
                    panic!("rim is not a quad")
                };
                assert!(c == a + n && d == b + n);
                let id = shell.corner_edges[4 * f];
                assert!(id > last && (id as usize) < edges);
                last = id;
                // The source face runs a -> b along this boundary edge.
                let owner = (0..4 * faces)
                    .find(|&k| mesh.corner_verts[k] == a && mesh.corner_verts[next_corner(k)] == b)
                    .context("rim owner")?;
                assert_eq!(mesh.corner_edges[owner], id);
                assert_eq!(shell.material_indices[f], mesh.material_indices[owner / 4]);
                assert_eq!(shell.uvs[4 * f], shell.uvs[4 * f + 3]);
                assert_eq!(shell.uvs[4 * f + 1], shell.uvs[4 * f + 2]);
                assert_eq!(shell.uvs[4 * f + 1], mesh.uvs[owner]);
            }
            for (c, &e) in shell.corner_edges.iter().enumerate() {
                let [a, b] = shell.edges[e as usize];
                let (p, q) = (shell.corner_verts[c], shell.corner_verts[next_corner(c)]);
                assert!((a, b) == (p, q) || (a, b) == (q, p));
            }
        }
        Ok(())
    }

    #[test]
    fn pc48_smooth_fans_stop_at_flat_faces_and_sharp_edges() -> Result<()> {
        for i in 0..TRIALS {
            let mut next = rng(i);
            let (w, h) = (1 + i % 4, 1 + (i / 4) % 4);
            let mut mesh = grid(w, h, || 0.5 * unit(&mut next))?;
            mesh.sharp_face = (0..w * h)
                .map(|_| i % 3 != 0 && next().is_multiple_of(4))
                .collect();
            mesh.sharp_edge = (0..mesh.edges.len())
                .map(|_| i % 5 != 0 && next().is_multiple_of(4))
                .collect();
            let point = |c: usize| Vec3::from(mesh.positions[mesh.corner_verts[c] as usize]);
            let normal: Vec<Vec3> = (0..w * h)
                .map(|f| {
                    let mut sum = Vec3::ZERO;
                    for c in 4 * f..4 * f + 4 {
                        let (a, b) = (point(c), point(next_corner(c)));
                        sum += Vec3::new(
                            (a.y - b.y) * (a.z + b.z),
                            (a.z - b.z) * (a.x + b.x),
                            (a.x - b.x) * (a.y + b.y),
                        );
                    }
                    sum.normalize()
                })
                .collect();
            let (fan, _) = fans(&mesh, |e, f, g| {
                !mesh.sharp_edge[e] && !mesh.sharp_face[f] && !mesh.sharp_face[g]
            });
            let mut sums = std::collections::HashMap::<(i32, usize), (Vec3, usize)>::new();
            for c in 0..4 * w * h {
                let angle = (point(prev(c)) - point(c))
                    .normalize()
                    .dot((point(next_corner(c)) - point(c)).normalize())
                    .clamp(-1., 1.)
                    .acos();
                let entry = sums.entry((mesh.corner_verts[c], fan[c])).or_default();
                entry.0 += normal[c / 4] * angle;
                entry.1 += 1;
            }
            let out = geometry::lower(&mesh, vec![[7; 16]])?;
            assert_eq!(out.indices.len(), 2 * w * h);
            if !mesh.sharp_edge.contains(&true) {
                // An evaluated cage has no edge domain. Its fans are the same.
                let mut bare = mesh.clone();
                bare.edges.clear();
                bare.corner_edges.clear();
                bare.sharp_edge.clear();
                let again = geometry::lower(&bare, vec![[7; 16]])?;
                assert_eq!(again.corner_normals, out.corner_normals);
                assert_eq!(again.normals, out.normals);
            }
            let mixed = mesh.sharp_face.contains(&true) || mesh.sharp_edge.contains(&true);
            assert_eq!(out.corner_normals, mixed);
            for (t, tri) in out.indices.iter().enumerate() {
                for (k, &v) in tri.iter().enumerate() {
                    let c = (4 * (t / 2)..4 * (t / 2) + 4)
                        .find(|&c| mesh.corner_verts[c] as u32 == v)
                        .context("triangle leaves its polygon")?;
                    let (sum, size) = sums[&(v as i32, fan[c])];
                    let actual = Vec3::from(if mixed {
                        out.normals[3 * t + k]
                    } else {
                        out.normals[v as usize]
                    });
                    assert!((actual.length() - 1.).abs() < 1e-5);
                    if size == 1 && mixed {
                        // A lone corner takes its face normal unchanged.
                        assert!(actual.abs_diff_eq(normal[t / 2], 2e-6), "trial {i}");
                    } else {
                        assert!(actual.abs_diff_eq(sum.normalize(), 1e-3), "trial {i}");
                    }
                    assert_eq!(out.tri_flags[t] & 1 == 0, mesh.sharp_face[t / 2]);
                }
            }
        }
        // Moving loop normals. The saved cube is flat shaded, so every
        // sample owns one normal per triangle corner, indexed by the center
        // sample's triangles even where a deformed quad flips its diagonal.
        let file = Blend::parse(DATA)?;
        let cube = file
            .objects()
            .find(|o| o.name == "Sculpt")
            .context("fixture cube")?;
        let cage = file.mesh(cube.data)?;
        let mut flips = 0;
        for i in 0..TRIALS {
            let mut next = rng(i);
            let samples: Vec<Vec<[f32; 3]>> = (0..3)
                .map(|_| {
                    cage.positions
                        .iter()
                        .map(|p| p.map(|c| c + 3. * (unit(&mut next) - 0.5)))
                        .collect()
                })
                .collect();
            let center = i % 3;
            let (corners, values) = crate::blend_bridge::surface::motion_samples::normals(
                &file,
                &cube,
                &samples.iter().collect::<Vec<_>>(),
                center,
                1 << 20,
            )
            .context("moving normals")?;
            let lowered = |s: usize| {
                let mut mesh = cage.clone();
                mesh.positions.clone_from(&samples[s]);
                mesh.normals.clear();
                geometry::lower(&mesh, vec![[7; 16]])
            };
            let reference = lowered(center)?;
            assert_eq!(corners, 36);
            assert_eq!(values.len(), 3 * 36 * 3);
            for (s, sample) in samples.iter().enumerate() {
                flips += usize::from(lowered(s)?.indices != reference.indices);
                for (t, tri) in reference.indices.iter().enumerate() {
                    let face = cage.face_verts(t / 2).unwrap();
                    assert!(tri.iter().all(|v| face.contains(&(*v as i32))));
                    let point = |k: usize| Vec3::from(sample[face[k] as usize]);
                    let mut plane = Vec3::ZERO;
                    for k in 0..4 {
                        let (a, b) = (point(k), point((k + 1) % 4));
                        plane += Vec3::new(
                            (a.y - b.y) * (a.z + b.z),
                            (a.z - b.z) * (a.x + b.x),
                            (a.x - b.x) * (a.y + b.y),
                        );
                    }
                    for k in 0..3 {
                        let at = 3 * (s * 36 + 3 * t + k);
                        let actual = Vec3::from_slice(&values[at..at + 3]);
                        assert!(actual.abs_diff_eq(plane.normalize(), 1e-5), "trial {i}");
                    }
                }
            }
        }
        assert!(flips > TRIALS / 8, "only {flips} diagonal flips");
        Ok(())
    }

    // Subdivide the ring around a vertex until only its tangent plane is
    // left: the edge points then lie along the limit tangents.
    fn converged_ring(center: Vec3, edges: &[Vec3], diagonals: &[Vec3]) -> Vec<glam::DVec3> {
        let n = edges.len();
        let mut v = center.as_dvec3();
        let mut e: Vec<_> = edges.iter().map(|p| p.as_dvec3()).collect();
        let mut f: Vec<_> = diagonals.iter().map(|p| p.as_dvec3()).collect();
        for _ in 0..120 {
            let faces: Vec<_> = (0..n)
                .map(|i| (v + e[i] + f[i] + e[(i + 1) % n]) / 4.)
                .collect();
            let around: Vec<_> = (0..n)
                .map(|i| (v + e[i] + faces[(i + n - 1) % n] + faces[i]) / 4.)
                .collect();
            let q = faces.iter().sum::<glam::DVec3>() / n as f64;
            let r = e.iter().map(|&p| (v + p) / 2.).sum::<glam::DVec3>() / n as f64;
            v = (q + 2. * r + (n as f64 - 3.) * v) / n as f64;
            // Subdivision is affine, so keep the ring centered and unit sized.
            let size = around.iter().map(|p| (*p - v).length()).fold(0., f64::max);
            e = around.iter().map(|p| (*p - v) / size).collect();
            f = faces.iter().map(|p| (*p - v) / size).collect();
            v = glam::DVec3::ZERO;
        }
        e
    }
    fn limit_tangents(mesh: &Mesh) -> Result<subdivision::LimitTangents> {
        subdivision::begin_limit_tangents();
        let level = ba_geonodes_gpu::Subsurf {
            levels: 1,
            simple: false,
        };
        let refined = evaluate(
            mesh,
            &[Step::Subdivision(Modifier::Subsurf(level), 3)],
            &mut (1 << 20),
        );
        let tangents = subdivision::take_limit_tangents();
        refined?;
        tangents.context("limit tangents")
    }

    #[test]
    fn pc49_limit_tangents_follow_the_refined_cage() -> Result<()> {
        let file = Blend::parse(DATA)?;
        let cube = file
            .objects()
            .find(|o| o.name == "Sculpt")
            .context("fixture cube")?;
        let cube = file.mesh(cube.data)?;
        for i in 0..TRIALS {
            let mut next = rng(i);
            let (w, h) = (2 + i % 3, 2 + (i / 3) % 3);
            let mut vector = || {
                Vec3::new(
                    unit(&mut next) - 0.5,
                    unit(&mut next) - 0.5,
                    unit(&mut next) - 0.5,
                )
            };
            // An affine image of a regular grid is its own limit surface.
            let (origin, ax, ay) = (vector(), vector() + Vec3::X, vector() + Vec3::Y);
            let mut mesh = grid(w, h, || 0.)?;
            for p in &mut mesh.positions {
                *p = (origin + ax * p[0] + ay * p[1]).to_array();
            }
            let field = limit_tangents(&mesh)?;
            let n = mesh.positions.len();
            // Level one keeps the cage, then lists one point per edge.
            let toward = |field: &subdivision::LimitTangents, a: usize, b: usize| {
                let edge = mesh
                    .edges
                    .iter()
                    .position(|e| {
                        e.map(|v| v as usize) == [a, b] || e.map(|v| v as usize) == [b, a]
                    })
                    .unwrap();
                field.lookup(a as u32, (n + edge) as u32)
            };
            let shift = vector();
            let scale = 0.5 + unit(&mut next);
            let mut moved = mesh.clone();
            for p in &mut moved.positions {
                *p = (shift + scale * Vec3::from(*p)).to_array();
            }
            let other = limit_tangents(&moved)?;
            for y in 1..h {
                for x in 1..w {
                    let v = y * (w + 1) + x;
                    let [right, left, up, down] = [v + 1, v - 1, v + w + 1, v - w - 1]
                        .map(|to| toward(&field, v, to).unwrap());
                    assert!(right.abs_diff_eq(-left, 1e-5) && up.abs_diff_eq(-down, 1e-5));
                    assert!(right.normalize().dot(ax.normalize()) > 0.99999, "trial {i}");
                    assert!(up.normalize().dot(ay.normalize()) > 0.99999, "trial {i}");
                    // Translating the cage changes nothing; scaling is linear.
                    let scaled = toward(&other, v, v + 1).unwrap();
                    assert!(scaled.abs_diff_eq(scale * right, 1e-5), "trial {i}");
                }
            }
            // An open boundary has no closed ring of faces.
            assert!(toward(&field, 0, 1).is_none());
            // An uneven fan of quads around a vertex of valence 3, 5 or 8.
            // Its limit tangents are found independently by subdividing
            // the ring until only the tangent plane is left.
            let valence = [3, 5, 8][i % 3];
            let mut fan = Mesh {
                positions: vec![[
                    0.2 * unit(&mut next),
                    0.2 * unit(&mut next),
                    0.5 * unit(&mut next),
                ]],
                face_offsets: vec![0],
                ..Mesh::default()
            };
            for k in 0..2 * valence {
                let angle =
                    std::f32::consts::PI * (k as f32 + 0.6 * unit(&mut next)) / valence as f32;
                let radius = (1. + (k % 2) as f32) * (0.7 + 0.6 * unit(&mut next));
                fan.positions.push([
                    radius * angle.cos(),
                    radius * angle.sin(),
                    unit(&mut next) - 0.5,
                ]);
            }
            for k in 0..valence as i32 {
                let after = (k + 1) % valence as i32;
                fan.corner_verts
                    .extend([0, 1 + 2 * k, 2 + 2 * k, 1 + 2 * after]);
                fan.face_offsets.push(fan.corner_verts.len() as i32);
            }
            stack_geometry::edges(&mut fan)?;
            let at = |v: i32| Vec3::from(fan.positions[v as usize]).as_dvec3();
            let face: Vec<_> = (0..valence as i32)
                .map(|k| {
                    let after = (k + 1) % valence as i32;
                    (at(0) + at(1 + 2 * k) + at(2 + 2 * k) + at(1 + 2 * after)) / 4.
                })
                .collect();
            let edge: Vec<_> = (0..valence)
                .map(|k| {
                    let spoke = at(1 + 2 * k as i32);
                    (at(0) + spoke + face[(k + valence - 1) % valence] + face[k]) / 4.
                })
                .collect();
            let q = face.iter().sum::<glam::DVec3>() / valence as f64;
            let r = (0..valence as i32)
                .map(|k| (at(0) + at(1 + 2 * k)) / 2.)
                .sum::<glam::DVec3>()
                / valence as f64;
            let middle = (q + 2. * r + (valence as f64 - 3.) * at(0)) / valence as f64;
            let narrow = |points: &[glam::DVec3]| -> Vec<Vec3> {
                points.iter().map(|p| p.as_vec3()).collect()
            };
            let ring = converged_ring(middle.as_vec3(), &narrow(&edge), &narrow(&face));
            let field = limit_tangents(&fan)?;
            let total = fan.positions.len();
            let mut found = Vec::new();
            for (k, expected) in ring.iter().enumerate() {
                let spoke = fan
                    .edges
                    .iter()
                    .position(|e| e.contains(&0) && e.contains(&(1 + 2 * k as i32)))
                    .unwrap();
                let tangent = field
                    .lookup(0, (total + spoke) as u32)
                    .context("fan tangent")?
                    .as_dvec3();
                let angle = tangent.angle_between(*expected).to_degrees();
                assert!(angle < 1e-4, "trial {i} valence {valence}: {angle} degrees");
                found.push(tangent);
            }
            let normal = found[0].cross(found[1]).normalize();
            let expected = ring[0].cross(ring[1]).normalize();
            assert!(
                normal.angle_between(expected).to_degrees() < 1e-4,
                "trial {i}"
            ); // Around a valence-three corner the tangents are the first
            // Fourier mode of the ring: they cancel and stay off zero.
            let mut solid = cube.clone();
            for p in &mut solid.positions {
                *p = (origin + ax * p[0] + ay * p[1] + ax.cross(ay) * p[2]).to_array();
            }
            let field = limit_tangents(&solid)?;
            for v in 0..8 {
                let ring: Vec<Vec3> = solid
                    .edges
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| e.contains(&(v as i32)))
                    .map(|(e, _)| field.lookup(v, (8 + e) as u32).unwrap())
                    .collect();
                assert_eq!(ring.len(), 3);
                let longest = ring.iter().map(|t| t.length()).fold(0., f32::max);
                assert!(longest > 1e-3);
                assert!((ring[0] + ring[1] + ring[2]).length() < 1e-4 * longest.max(1.));
            }
        }
        Ok(())
    }
    #[test]
    fn pc50_field_trigonometry_and_smooth_ranges() -> Result<()> {
        let engine = Engine::cpu();
        let mut topology = Topology::default();
        topology.push(&[0, 1, 2]);
        let x = || {
            Box::new(FieldExpr::SeparateXYZ(
                Box::new(FieldExpr::Position),
                Axis::X,
            ))
        };
        let constant = |v: f32| Box::new(FieldExpr::Float(v));
        for i in 0..TRIALS {
            let mut next = rng(i);
            let mut values: Vec<f32> = (0..3).map(|_| 16. * unit(&mut next) - 8.).collect();
            values.sort_by(f32::total_cmp);
            let points: Vec<_> = values.iter().map(|&v| Vec3::new(v, 0., 0.)).collect();
            let cage = Cage::new(&engine, &points, topology.clone(), &[])?;
            let wave = FieldExpr::CombineXYZ(
                Box::new(FieldExpr::Sine(x())),
                Box::new(FieldExpr::Cosine(x())),
                Box::new(FieldExpr::Absolute(x())),
            );
            let moved = ba_geonodes_gpu::set_position(
                &engine,
                &cage,
                &FieldExpr::Position,
                &wave,
                &FieldExpr::Bool(true),
            )?
            .positions
            .cpu()?
            .to_vec();
            for (p, &v) in moved.iter().zip(&values) {
                let expected = Vec3::new(v + v.sin(), v.cos(), v.abs());
                assert!(p.truncate().abs_diff_eq(expected, 1e-6), "trial {i}");
            }
            let (from_min, to_min) = (8. * unit(&mut next) - 4., 4. * unit(&mut next) - 2.);
            let from_max = if i % 16 == 0 {
                from_min
            } else {
                8. * unit(&mut next) - 4.
            };
            let to_max = 4. * unit(&mut next) - 2.;
            let smoother = i % 2 == 1;
            let range = FieldExpr::CombineXYZ(
                constant(0.),
                Box::new(FieldExpr::MapRangeSmooth {
                    value: x(),
                    from_min: constant(from_min),
                    from_max: constant(from_max),
                    to_min: constant(to_min),
                    to_max: constant(to_max),
                    smoother,
                }),
                constant(0.),
            );
            let mapped = ba_geonodes_gpu::set_position(
                &engine,
                &cage,
                &FieldExpr::Position,
                &range,
                &FieldExpr::Bool(true),
            )?
            .positions
            .cpu()?
            .to_vec();
            let mut last = None;
            for (p, &v) in mapped.iter().zip(&values) {
                let t = if from_max == from_min {
                    0.
                } else {
                    f64::from((v - from_min) / (from_max - from_min)).clamp(0., 1.)
                };
                let factor = if smoother {
                    t * t * t * (t * (t * 6. - 15.) + 10.)
                } else {
                    (3. - 2. * t) * t * t
                };
                let expected = f64::from(to_min) + factor * f64::from(to_max - to_min);
                assert!((f64::from(p.y) - expected).abs() < 1e-5, "trial {i}");
                assert!(p.y >= to_min.min(to_max) - 1e-5 && p.y <= to_min.max(to_max) + 1e-5);
                assert_eq!((p.x, p.z), (v, 0.));
                // Both curves are monotone in the input for a fixed range.
                if let Some(before) = last {
                    let rising = (from_max > from_min) == (to_max > to_min);
                    assert!(if rising {
                        p.y >= before - 1e-5
                    } else {
                        p.y <= before + 1e-5
                    });
                }
                last = Some(p.y);
            }
        }
        Ok(())
    }
}
