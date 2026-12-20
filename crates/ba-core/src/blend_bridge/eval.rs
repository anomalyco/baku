//! Evaluate on the authored polygon cage. Triangulating first would turn
//! every quad diagonal into a subdivision edge and split UV seams into cracks.
//! Unsupported stacks keep the authored mesh, never a partial stack.
use super::{corner_uv, geometry, modifiers};
use anyhow::{Context, Result, ensure};
use ba_blend::{Blend, mesh::Mesh, scene::Object};
use ba_geonodes_gpu::{Engine, Mesh as Cage, Modifier, Topology};
use ba_scene_graph::{Id, Mesh as RenderMesh};
use glam::Vec3;

// Host topology planners use transient adjacency and subdivision stencils.
// Bound expansion before allocating, including a sequence of small arrays.
const MAX_CORNERS: usize = 2_000_000;

fn charge(remaining: &mut usize, cost: usize) -> Result<()> {
    ensure!(cost <= MAX_CORNERS, "modifier expansion limit");
    *remaining = remaining
        .checked_sub(cost)
        .context("scene modifier work limit")?;
    Ok(())
}

fn preflight(op: &Modifier, cage: &Cage, remaining: &mut usize) -> Result<()> {
    let factor = match op {
        Modifier::Array(a) => {
            // The merge grid can degenerate to a single bucket of coincident
            // points. Bound adjacent-copy pair checks as well as output size.
            if a.merge.is_some() {
                let n = cage.vertex_count();
                ensure!(
                    n.saturating_mul(n)
                        .saturating_mul(a.count.saturating_sub(1) as usize)
                        <= 32_000_000,
                    "array weld work limit"
                );
            }
            a.count as usize
        }
        Modifier::Mirror(m) => 1 << m.axes.iter().filter(|&&axis| axis).count(),
        Modifier::Solidify(_) => 6,
        Modifier::Bevel(b) => {
            ensure!(
                cage.topology.faces().all(|f| f.len() <= 256),
                "large bevel face"
            );
            4 * (1 + b.segments as usize)
        }
        Modifier::Subsurf(s) => {
            ensure!(s.levels <= 4, "subdivision level limit");
            // Catmull-Clark composes a face stencil for each incident edge.
            // A single enormous polygon can otherwise cost quadratic work.
            ensure!(
                cage.topology.faces().all(|f| f.len() <= 256),
                "large subdivision face"
            );
            4usize.pow(s.levels)
        }
        Modifier::Displace(_) => 1,
        Modifier::Armature(_) => anyhow::bail!("skinning must precede cage evaluation"),
    };
    let size = cage.vertex_count().max(cage.topology.indices.len());
    ensure!(factor > 0, "invalid expansion");
    charge(remaining, size.saturating_mul(factor))
}

// The evaluator bevels every edge. Never apply it to coplanar grid
// edges that Blender excludes via the angle limit.
fn all_edges_selected(cage: &Cage, angle: f32) -> Result<bool> {
    let threshold = (angle + 0.000000175).cos();
    let pos = cage.positions.cpu()?;
    let mut adjacent = std::collections::HashMap::new();
    for face in cage.topology.faces() {
        let edges = || {
            face.iter()
                .copied()
                .zip(face.iter().copied().cycle().skip(1))
        };
        let normal = edges()
            .map(|(a, b)| pos[a as usize].truncate().cross(pos[b as usize].truncate()))
            .sum::<Vec3>()
            .normalize_or_zero();
        for (a, b) in edges() {
            if let Some(other) = adjacent.insert((a.min(b), a.max(b)), normal)
                && normal.dot(other) >= threshold
            {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

enum Step {
    Geometry(Modifier, Option<f32>),
    Triangulate { min: usize, quad: i64, ngon: i64 },
}

// A Triangulate modifier changes the cage seen by *subsequent* modifiers.
// Preserve face ownership and gather UVs by loop, never by vertex ID.
fn triangulate(
    engine: &Engine,
    cage: &Cage,
    uv: &mut Vec<[f32; 2]>,
    min: usize,
    quad: i64,
    ngon: i64,
) -> Result<Cage> {
    let mut topo = Topology::default();
    let mut loop_uv = Vec::new();
    let mut owners = Vec::new();
    let mut triangles = Vec::new();
    let positions = cage.positions.cpu()?;
    for (i, face) in cage.topology.faces().enumerate() {
        let start = cage.topology.face_offsets[i] as usize;
        if face.len() < min {
            topo.push(face);
            owners.push(i as u32);
            if !uv.is_empty() {
                loop_uv.extend_from_slice(&uv[start..start + face.len()]);
            }
            continue;
        }
        ensure!(
            topo.indices.len() + 3 * (face.len() - 2) <= MAX_CORNERS,
            "triangulation limit"
        );
        let point = |j: usize| positions[face[j] as usize].truncate();
        if face.len() == 4 {
            let a = point(0).distance_squared(point(2));
            let b = point(1).distance_squared(point(3));
            let fixed = match quad {
                1 => true,
                2 => false,
                3 => a < b,
                4 => a > b,
                _ => anyhow::bail!("unsupported quad beauty split"),
            };
            triangles.clear();
            triangles.extend(if fixed {
                [[0, 1, 2], [0, 2, 3]]
            } else {
                [[1, 2, 3], [1, 3, 0]]
            });
        } else {
            ensure!(ngon == 1, "unsupported n-gon beauty split");
            crate::triangulate::checked_triangles(
                face.len(),
                |j| point(j).to_array(),
                &mut triangles,
            )?;
        }
        for triangle in &triangles {
            topo.push(&triangle.map(|j| face[j]));
            owners.push(i as u32);
            if !uv.is_empty() {
                loop_uv.extend(triangle.map(|j| uv[start + j]));
            }
        }
    }
    *uv = loop_uv;
    Cage::from_parts(
        engine,
        cage.positions.clone(),
        cage.uvs.clone(),
        topo,
        ba_geonodes_gpu::gather(engine, &cage.materials, &owners)?,
        ba_geonodes_gpu::gather(engine, &cage.smooth, &owners)?,
    )
}
fn polygon_mesh(mesh: &Mesh, stack: &[Step], remaining: &mut usize) -> Result<Mesh> {
    // Charge every stage before allocating, including unsuccessful attempts.
    charge(remaining, mesh.positions.len().max(mesh.corner_verts.len()))?;
    let engine = Engine::cpu();
    let topo = Topology {
        indices: mesh.corner_verts.iter().map(|&i| i as u32).collect(),
        face_offsets: mesh.face_offsets.iter().map(|&i| i as u32).collect(),
    };
    let mut uv = mesh.uvs.to_vec();
    ensure!(
        uv.is_empty() || uv.len() == topo.indices.len(),
        "invalid UV domain"
    );
    let mut cage = Cage::from_parts(
        &engine,
        engine.upload(
            &mesh
                .positions
                .iter()
                .map(|&p| Vec3::from(p).extend(1.))
                .collect::<Vec<_>>(),
        )?,
        engine.upload(&[])?,
        topo,
        engine.upload(
            &(0..mesh.face_count())
                .map(|i| mesh.material_indices.get(i).copied().unwrap_or(0).max(0) as u32)
                .collect::<Vec<_>>(),
        )?,
        engine.upload(
            &(0..mesh.face_count())
                .map(|i| u32::from(!mesh.sharp_face.get(i).copied().unwrap_or(false)))
                .collect::<Vec<_>>(),
        )?,
    )?;
    for step in stack {
        let (op, limit) = match step {
            Step::Geometry(op, limit) => (op, limit),
            Step::Triangulate { min, quad, ngon } => {
                let corners = cage
                    .topology
                    .faces()
                    .map(|f| {
                        if f.len() < *min {
                            f.len()
                        } else {
                            3 * (f.len() - 2)
                        }
                    })
                    .sum::<usize>();
                charge(remaining, corners.max(cage.vertex_count()))?;
                cage = triangulate(&engine, &cage, &mut uv, *min, *quad, *ngon)?;
                continue;
            }
        };
        preflight(op, &cage, remaining)?;
        if let Some(angle) = limit {
            ensure!(
                all_edges_selected(&cage, *angle)?,
                "partial bevel edge mask"
            );
        }
        let next = op.apply(&engine, &cage)?;
        next.validate()?;
        if !uv.is_empty() {
            uv = corner_uv::remap(op, &cage, &next, &uv)?;
            ensure!(
                uv.len() == next.topology.indices.len(),
                "UV topology mismatch"
            );
        }
        cage = next;
    }
    Ok(Mesh {
        positions: cage
            .positions
            .cpu()?
            .iter()
            .map(|p| p.truncate().to_array())
            .collect(),
        face_offsets: cage
            .topology
            .face_offsets
            .iter()
            .map(|&i| i as i32)
            .collect(),
        corner_verts: cage.topology.indices.iter().map(|&i| i as i32).collect(),
        material_indices: cage.materials.cpu()?.iter().map(|&i| i as i32).collect(),
        sharp_face: cage.smooth.cpu()?.iter().map(|&s| s == 0).collect(),
        uvs: uv.into(),
        ..Mesh::default()
    })
}

pub(super) fn lower(
    file: &Blend<'_>,
    mesh: &mut Mesh,
    object: &Object,
    slots: &[Id],
    skin: Option<Vec<[f32; 3]>>,
    remaining: &mut usize,
) -> Result<RenderMesh> {
    let mut active = object.modifiers.iter().filter(|m| m.show_render).peekable();
    let armature = active.peek().is_some_and(|m| m.kind == "ARMATURE");
    if armature {
        active.next();
    }
    let mut stack = Vec::new();
    for m in active {
        ensure!(stack.len() < 32, "modifier stack limit");
        if m.kind == "TRIANGULATE" {
            let v = file.get(m.old).context("missing triangulate")?;
            ensure!(v.int("flag") & 2 == 0, "keep custom normals");
            stack.push(Step::Triangulate {
                min: v.int("min_vertices").max(4) as usize,
                quad: v.int("quad_method"),
                ngon: v.int("ngon_method"),
            });
            continue;
        }
        let op = modifiers::decode(file, m).context("unsupported modifier")?;
        let angle = file
            .get(m.old)
            .filter(|v| m.kind == "BEVEL" && v.int("lim_flags") & 8 != 0)
            .map(|v| v.float("bevel_angle"));
        stack.push(Step::Geometry(op, angle));
    }
    // A skin changes positions, not polygon connectivity. Temporarily
    // replace the position domain instead of cloning the entire cage for
    // each skinned user. Always restore the authored streams on failure.
    if armature {
        let mut positions = skin.context("unresolved armature")?;
        ensure!(
            positions.len() == mesh.positions.len(),
            "skin vertex count mismatch"
        );
        std::mem::swap(&mut mesh.positions, &mut positions);
        let normals = std::mem::take(&mut mesh.normals);
        let custom = mesh.custom_normals.take();
        let result = finish(mesh, &stack, slots, remaining);
        mesh.custom_normals = custom;
        mesh.normals = normals;
        mesh.positions = positions;
        result
    } else {
        finish(mesh, &stack, slots, remaining)
    }
}

fn finish(mesh: &Mesh, stack: &[Step], slots: &[Id], remaining: &mut usize) -> Result<RenderMesh> {
    if stack.is_empty() {
        charge(remaining, mesh.positions.len().max(mesh.corner_verts.len()))?;
        return geometry::lower(mesh, slots.to_vec());
    }
    ensure!(!mesh.corner_verts.is_empty(), "empty modifier cage");
    let evaluated = polygon_mesh(mesh, stack, remaining)?;
    geometry::lower(&evaluated, slots.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shortest_diagonal_before_subdivision() -> Result<()> {
        let mesh = Mesh {
            positions: vec![[0., 0., 0.], [1., 0., 0.], [2., 2., 0.], [0., 1., 0.]],
            corner_verts: vec![0, 1, 2, 3],
            face_offsets: vec![0, 4],
            material_indices: vec![3],
            sharp_face: vec![true],
            uvs: vec![[0., 0.], [1., 0.], [1., 1.], [0., 1.]].into(),
            ..Mesh::default()
        };
        let steps = [
            Step::Triangulate {
                min: 4,
                quad: 3,
                ngon: 0,
            },
            Step::Geometry(
                Modifier::Subsurf(ba_geonodes_gpu::Subsurf {
                    levels: 1,
                    simple: true,
                }),
                None,
            ),
        ];
        let mut budget = 29;
        assert!(polygon_mesh(&mesh, &steps, &mut budget).is_err());
        assert_eq!(budget, 19);
        let mut budget = 34;
        let output = polygon_mesh(&mesh, &steps, &mut budget)?;
        assert_eq!(budget, 0);
        assert_eq!(output.face_count(), 6);
        assert_eq!(output.material_indices, [3; 6]);
        assert_eq!(output.sharp_face, [true; 6]);
        assert_eq!(output.uvs.len(), 24);
        assert!(output.positions.contains(&[0.5, 0.5, 0.]));
        Ok(())
    }
}
