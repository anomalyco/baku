use crate::{Binding, Engine, Mesh, Result, Topology, Vec4, ensure};

const WELD_INSERT_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read_write> weld_head: array<atomic<u32>>;
@group(0) @binding(1) var<storage, read_write> weld_next: array<u32>;
@group(0) @binding(2) var<storage, read> weld_pos: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> weld_params: array<u32>;

fn weld_hash(c: vec3<i32>, mask: u32) -> u32 {
    var h: u32 = 2166136261u;
    h = (h ^ bitcast<u32>(c.x)) * 16777619u;
    h = (h ^ bitcast<u32>(c.y)) * 16777619u;
    h = (h ^ bitcast<u32>(c.z)) * 16777619u;
    h = h ^ (h >> 16u);
    h = h * 0x7feb352du;
    h = h ^ (h >> 15u);
    return h & mask;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let n = weld_params[0];
    if (i >= n) {
        return;
    }
    let dist = bitcast<f32>(weld_params[2]);
    let p = weld_pos[i].xyz;
    let cell = vec3<i32>(
        i32(floor(p.x / dist)),
        i32(floor(p.y / dist)),
        i32(floor(p.z / dist)),
    );
    let h = weld_hash(cell, weld_params[1]);
    let prev = atomicExchange(&weld_head[h], i);
    weld_next[i] = prev;
}
"#;

const WELD_NEIGHBOR_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read_write> weld_head: array<atomic<u32>>;
@group(0) @binding(1) var<storage, read_write> weld_next: array<u32>;
@group(0) @binding(2) var<storage, read> weld_pos: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> weld_rep: array<u32>;
@group(0) @binding(4) var<storage, read> weld_params: array<u32>;

fn weld_hash(c: vec3<i32>, mask: u32) -> u32 {
    var h: u32 = 2166136261u;
    h = (h ^ bitcast<u32>(c.x)) * 16777619u;
    h = (h ^ bitcast<u32>(c.y)) * 16777619u;
    h = (h ^ bitcast<u32>(c.z)) * 16777619u;
    h = h ^ (h >> 16u);
    h = h * 0x7feb352du;
    h = h ^ (h >> 15u);
    return h & mask;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let n = weld_params[0];
    if (i >= n) {
        return;
    }
    let mask = weld_params[1];
    let dist = bitcast<f32>(weld_params[2]);
    let pi = weld_pos[i].xyz;
    let cell = vec3<i32>(
        i32(floor(pi.x / dist)),
        i32(floor(pi.y / dist)),
        i32(floor(pi.z / dist)),
    );
    var best = i;
    for (var dz: i32 = -1; dz <= 1; dz = dz + 1) {
        for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
            for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                let h = weld_hash(cell + vec3<i32>(dx, dy, dz), mask);
                var cur = atomicLoad(&weld_head[h]);
                var steps: u32 = 0u;
                loop {
                    if (cur == 0xffffffffu || steps >= n) {
                        break;
                    }
                    if (cur != i) {
                        let delta = pi-weld_pos[cur].xyz;
                        let dd=dot(delta,delta);
                        if (dd <= dist*dist && cur < best) {
                            best = cur;
                        }
                    }
                    cur = weld_next[cur];
                    steps = steps + 1u;
                }
            }
        }
    }
    weld_rep[i] = best;
}
"#;

pub fn merge_by_distance(e: &Engine, m: &Mesh, distance: f32) -> Result<Mesh> {
    ensure!(
        distance.is_finite() && distance >= 0.0,
        "merge_by_distance requires a finite non-negative distance"
    );
    if distance == 0.0 {
        return Ok(m.clone());
    }

    let n = m.positions.len();
    if n == 0 {
        return Ok(m.clone());
    }
    ensure!(n <= u32::MAX as usize, "too many vertices to weld");
    crate::check_size(n)?;
    ensure!(
        m.uvs.len() == n,
        "uv buffer length does not match vertex count"
    );

    let raw_representatives = if e.is_gpu() {
        let hash_len = n.max(16).checked_next_power_of_two().unwrap_or(usize::MAX);
        crate::check_size(hash_len)?;
        let hash_mask = (hash_len - 1) as u32;
        let params = [n as u32, hash_mask, distance.to_bits()];

        let head = e.upload(&vec![u32::MAX; hash_len])?;
        let next_buf = e.alloc::<u32>(n)?;
        let rep_buf = e.alloc::<u32>(n)?;
        let params_buf = e.upload(&params)?;

        let insert_bindings: [&dyn Binding; 4] = [&head, &next_buf, &m.positions, &params_buf];
        e.dispatch("weld-insert", WELD_INSERT_WGSL, n, &insert_bindings)?;

        let neighbor_bindings: [&dyn Binding; 5] =
            [&head, &next_buf, &m.positions, &rep_buf, &params_buf];
        e.dispatch("weld-neighbor", WELD_NEIGHBOR_WGSL, n, &neighbor_bindings)?;

        e.download(&rep_buf)?
    } else {
        cpu_weld_representatives(m.positions.cpu()?, distance)?
    };

    ensure!(
        raw_representatives.len() == n,
        "weld representative map length mismatch"
    );

    let mut canonical = raw_representatives;
    for i in 0..n {
        let r = canonical[i] as usize;
        ensure!(r < n, "weld representative out of range");
        if r < i {
            canonical[i] = canonical[r];
        } else {
            ensure!(r == i, "weld representative must not exceed vertex index");
            canonical[i] = i as u32;
        }
    }

    let mut representative_ids: Vec<u32> = Vec::new();
    for (i, &root) in canonical.iter().enumerate() {
        if root as usize == i {
            representative_ids.push(i as u32);
        }
    }
    crate::check_size(representative_ids.len())?;

    let mut new_index = vec![u32::MAX; n];
    for (ni, &old) in representative_ids.iter().enumerate() {
        ensure!(ni < u32::MAX as usize, "welded vertex count exceeds u32");
        new_index[old as usize] = ni as u32;
    }

    let new_positions = crate::gather(e, &m.positions, &representative_ids)?;
    let new_uvs = crate::gather(e, &m.uvs, &representative_ids)?;

    let face_count = m.topology.face_count();
    ensure!(
        m.materials.len() == face_count,
        "materials buffer length does not match face count"
    );
    ensure!(
        m.smooth.len() == face_count,
        "smooth buffer length does not match face count"
    );

    let mut indices: Vec<u32> = Vec::new();
    let mut face_offsets: Vec<u32> = vec![0];
    let mut faces = Vec::with_capacity(face_count);
    for (fi, face) in m.topology.faces().enumerate() {
        let mut mapped: Vec<u32> = Vec::with_capacity(face.len());
        for &vi in face {
            let vi_usize = vi as usize;
            ensure!(vi_usize < n, "face index out of range");
            let root = canonical[vi_usize] as usize;
            ensure!(root < n, "welded root out of range");
            let ni = new_index[root];
            ensure!(ni != u32::MAX, "missing welded vertex mapping");
            if !mapped.contains(&ni) {
                mapped.push(ni);
            }
        }
        if mapped.len() < 3 {
            continue;
        }
        let end = indices
            .len()
            .checked_add(mapped.len())
            .ok_or_else(|| anyhow::anyhow!("welded topology length overflow"))?;
        ensure!(
            end <= u32::MAX as usize,
            "welded topology exceeds u32 index range"
        );
        indices.extend_from_slice(&mapped);
        face_offsets.push(end as u32);
        faces.push(fi as u32);
    }
    let new_materials = crate::gather(e, &m.materials, &faces)?;
    let new_smooth = crate::gather(e, &m.smooth, &faces)?;
    let mut output = Mesh::from_parts(
        e,
        new_positions,
        new_uvs,
        Topology {
            indices,
            face_offsets,
        },
        new_materials,
        new_smooth,
    )?;
    if face_count == 0 {
        output.normals = crate::gather(e, &m.normals, &representative_ids)?;
    }
    Ok(output)
}

fn cpu_weld_representatives(positions: &[Vec4], distance: f32) -> Result<Vec<u32>> {
    let n = positions.len();

    let cell_of = |p: Vec4| -> (i32, i32, i32) {
        (
            (p.x / distance).floor() as i32,
            (p.y / distance).floor() as i32,
            (p.z / distance).floor() as i32,
        )
    };

    let mut cells: crate::det::DetHashMap<(i32, i32, i32), Vec<u32>> =
        crate::det::DetHashMap::default();
    for (i, p) in positions.iter().enumerate() {
        cells.entry(cell_of(*p)).or_default().push(i as u32);
    }

    let dist2 = distance * distance;
    let mut reps = vec![0u32; n];
    for (i, p) in positions.iter().enumerate() {
        let (cx, cy, cz) = cell_of(*p);
        let mut best = i as u32;
        'scan: for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if let Some(list) = cells.get(&(
                        cx.wrapping_add(dx),
                        cy.wrapping_add(dy),
                        cz.wrapping_add(dz),
                    )) {
                        for &j in list {
                            // Each cell is filled in increasing index
                            // order. Later candidates cannot win either.
                            if j >= best {
                                break;
                            }
                            let q = positions[j as usize];
                            let ox = q.x - p.x;
                            let oy = q.y - p.y;
                            let oz = q.z - p.z;
                            if ox * ox + oy * oy + oz * oz <= dist2 {
                                best = j;
                                if best == 0 {
                                    break 'scan;
                                }
                            }
                        }
                    }
                }
            }
        }
        reps[i] = best;
    }
    Ok(reps)
}

#[cfg(test)]
mod tests {
    use super::merge_by_distance;
    use crate::{Engine, Mesh, Result, Topology, Vec3};

    #[test]
    fn welds_coincident_vertices() -> Result<()> {
        let engine = Engine::cpu();
        let mut topology = Topology::default();
        topology.push(&[0, 1, 2]);
        topology.push(&[3, 2, 1]);
        let positions = [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::ZERO];
        let mesh = Mesh::new(&engine, &positions, topology, &[])?;
        let welded = merge_by_distance(&engine, &mesh, 1.0e-5)?;
        assert_eq!(welded.vertex_count(), 3);
        assert_eq!(welded.topology.face_count(), 2);
        Ok(())
    }
}
