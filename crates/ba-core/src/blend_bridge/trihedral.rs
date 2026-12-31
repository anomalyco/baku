//! Circular three-segment profile at orthogonal, convex valence-three
//! corners. Replace the planner's flat cap with Blender's adjacent patch.
//! The dimensionless stencil is the unit octant of make_cube_corner_adj_vmesh
//! (profile 0.5, subdivide 2 -> 4, resample to 3, project to unit sphere).
//! Each corner reuses nine boundary points and inserts three inner points.
use anyhow::{Result, ensure};
use ba_data_abi::blend::mesh::Mesh;
use ba_geonodes_gpu::{Engine, Mesh as Cage, Topology};
use glam::{Vec2, Vec3};

const PATCH: [[u32; 4]; 6] = [
    [0, 3, 5, 4],
    [3, 7, 8, 5],
    [1, 6, 8, 7],
    [6, 10, 11, 8],
    [2, 9, 11, 10],
    [9, 4, 5, 11],
];

pub(super) fn refine(
    engine: &Engine,
    source: &Mesh,
    mesh: &mut Cage,
    uv: &mut Vec<[f32; 2]>,
    width: f32,
) -> Result<()> {
    let n = source.positions.len();
    if n == 0
        || source.edges.len() * 2 != 3 * n
        || source.corner_verts.len() != 3 * n
        || mesh.vertex_count() != 9 * n
        || mesh.topology.face_count() < n
    {
        return Ok(());
    }
    let mut directions = vec![[Vec3::ZERO; 3]; n];
    let mut degree = vec![0usize; n];
    for &[a, b] in &source.edges {
        for (v, w) in [(a as usize, b as usize), (b as usize, a as usize)] {
            let (Some(&a), Some(&b)) = (source.positions.get(v), source.positions.get(w)) else {
                return Ok(());
            };
            let edge = Vec3::from(a) - Vec3::from(b);
            if degree[v] >= 3 || edge.length() <= width * 2. {
                return Ok(());
            }
            directions[v][degree[v]] = edge.normalize();
            degree[v] += 1;
        }
    }
    if degree.iter().any(|&d| d != 3)
        || directions
            .iter()
            .any(|d| (0..3).any(|i| d[i].dot(d[(i + 1) % 3]).abs() > 1e-5))
    {
        return Ok(());
    }
    // Orthogonal incident edges alone do not imply a convex corner.
    // In particular a re-entrant corner on a prism has a local turn
    // opposite to its polygon's normal. Keep the original cage there.
    for offsets in source.face_offsets.windows(2) {
        let face = &source.corner_verts[offsets[0] as usize..offsets[1] as usize];
        let point = |i: usize| Vec3::from(source.positions[face[i % face.len()] as usize]);
        let origin = point(0);
        let normal = (1..face.len() - 1)
            .map(|i| (point(i) - origin).cross(point(i + 1) - origin))
            .sum::<Vec3>();
        for i in 0..face.len() {
            let incoming = point(i + 1) - point(i);
            let outgoing = point(i + 2) - point(i + 1);
            if incoming.cross(outgoing).dot(normal) <= 0. {
                return Ok(());
            }
        }
    }
    let pos = mesh.positions.cpu()?;
    let first = mesh.topology.face_count() - n;
    let mut new_pos = vec![glam::Vec4::ZERO; 12 * n];
    let mut map = vec![u32::MAX; pos.len()];
    let mut cap = vec![usize::MAX; n];
    let mut values = vec![[0.; 2]; if uv.is_empty() { 0 } else { 12 * n }];
    for (i, face) in mesh.topology.faces().enumerate().skip(first) {
        if face.len() != 9 {
            return Ok(());
        }
        let Some(&corner) = face.iter().find(|&&j| (j as usize) < 3 * n) else {
            return Ok(());
        };
        let v = source.corner_verts[corner as usize] as usize;
        if cap[v] != usize::MAX {
            return Ok(());
        }
        cap[v] = i;
        let axes = directions[v];
        let center = Vec3::from(source.positions[v]) - width * (axes[0] + axes[1] + axes[2]);
        let axis = |j: u32| (pos[j as usize].truncate() - center) / width;
        // BMesh walks the incident disk counter-clockwise and starts the
        // boundary between the last and first edges (opposite the middle).
        let Some(start) = face
            .iter()
            .position(|&j| (j as usize) < 3 * n && axis(j).dot(axes[1]) > 0.9999)
        else {
            return Ok(());
        };
        let at = |k: usize| face[(start + k) % 9];
        let basis = [axis(at(0)), axis(at(3)), axis(at(6))];
        if !basis.iter().all(|v| (v.length_squared() - 1.).abs() < 1e-4)
            || basis[0].cross(basis[1]).dot(basis[2]) < 0.9999
        {
            return Ok(());
        }
        let base = v * 12;
        for j in 0..3 {
            let dir = basis[j];
            let side = basis[(j + 1) % 3];
            let other = basis[(j + 2) % 3];
            let k = base + 3 + 3 * j;
            new_pos[base + j] = pos[at(3 * j) as usize];
            new_pos[k] = (center + width * (0.8664038 * dir + 0.499344 * side)).extend(1.);
            new_pos[k + 1] = (center + width * (0.8664038 * dir + 0.499344 * other)).extend(1.);
            new_pos[k + 2] =
                (center + width * (0.7366326 * dir + 0.4782116 * (side + other))).extend(1.);
            for (offset, index) in [(3 * j, base + j), (3 * j + 1, k), (3 * j + 8, k + 1)] {
                map[at(offset) as usize] = index as u32;
                if !uv.is_empty() {
                    values[index] =
                        uv[mesh.topology.face_offsets[i] as usize + (start + offset) % 9];
                }
            }
            if !uv.is_empty() {
                values[k + 2] = Vec2::from(values[k])
                    .lerp(values[k + 1].into(), 0.5)
                    .to_array();
            }
        }
    }
    ensure!(!map.contains(&u32::MAX), "incomplete bevel patch");
    let mut topo = Topology::default();
    let mut owners = Vec::new();
    let mut new_uv = Vec::new();
    for (i, face) in mesh.topology.faces().enumerate().take(first) {
        let points: Vec<_> = face.iter().map(|&v| map[v as usize]).collect();
        topo.push(&points);
        owners.push(i as u32);
        if !uv.is_empty() {
            let a = mesh.topology.face_offsets[i] as usize;
            new_uv.extend_from_slice(&uv[a..a + face.len()]);
        }
    }
    for (v, owner) in cap.into_iter().enumerate() {
        let mut add = |indices: &[u32]| {
            let ids: Vec<_> = indices.iter().map(|&i| i + (12 * v) as u32).collect();
            if !uv.is_empty() {
                new_uv.extend(ids.iter().map(|&id| values[id as usize]));
            }
            owners.push(owner as u32);
            topo.push(&ids);
        };
        for quad in PATCH {
            add(&quad);
        }
        add(&[5, 8, 11]);
    }
    *mesh = Cage::from_parts(
        engine,
        engine.upload(&new_pos)?,
        engine.upload(&[])?,
        topo,
        ba_geonodes_gpu::gather(engine, &mesh.materials, &owners)?,
        ba_geonodes_gpu::gather(engine, &mesh.smooth, &owners)?,
    )?;
    *uv = new_uv;
    Ok(())
}
