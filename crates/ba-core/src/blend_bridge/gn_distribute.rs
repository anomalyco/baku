//! Distribute Points on Faces: the corner-triangle sampling, Poisson
//! elimination and attribute propagation of
//! `node_geo_distribute_points_on_faces.cc`.

use super::mesh_nodes::{self, Attr, Data, Domain, Geo, Kind, Storage};
use super::node_noise;
use anyhow::{Result, bail, ensure};

pub(super) struct Rng {
    x: u64,
}

impl Rng {
    pub(super) fn new(seed: u32) -> Self {
        Self {
            x: ((seed as u64) << 16) | 0x330E,
        }
    }

    fn step(&mut self) {
        self.x = (0x5DEECE66Du64.wrapping_mul(self.x).wrapping_add(0xB)) & 0x0000_FFFF_FFFF_FFFF;
    }

    pub(super) fn skip(&mut self, n: usize) {
        for _ in 0..n {
            self.step();
        }
    }

    pub(super) fn get_float(&mut self) -> f32 {
        self.step();
        let value = (self.x >> 17) as i32 as u32;
        value as f32 / 0x8000_0000u32 as f32
    }

    pub(super) fn round_probabilistic(&mut self, x: f32) -> i32 {
        let fract = x - x.floor();
        let round_up = fract > self.get_float();
        x as i32 + i32::from(round_up)
    }

    pub(super) fn barycentric(&mut self) -> [f32; 3] {
        let mut rand1 = self.get_float();
        let mut rand2 = self.get_float();
        if rand1 + rand2 > 1.0f32 {
            rand1 = 1.0f32 - rand1;
            rand2 = 1.0f32 - rand2;
        }
        [rand1, rand2, 1.0f32 - rand1 - rand2]
    }
}

/// Triangle corners of a mesh, as `Mesh::corner_tris` caches them.
pub(super) fn corner_tris(geo: &Geo) -> Result<Vec<[usize; 3]>> {
    let mut out = Vec::new();
    let mut local = Vec::new();
    for face in 0..geo.face_count() {
        let range = geo.face(face);
        let count = range.len();
        let point = |i: usize| geo.positions[geo.corner_verts[range.start + i] as usize];
        if !super::geometry::corner_tris::corner_tris(count, point, &mut local) {
            bail!("unsupported face triangulation");
        }
        for tri in &local {
            out.push([
                range.start + tri[0],
                range.start + tri[1],
                range.start + tri[2],
            ]);
        }
    }
    Ok(out)
}

/// Same as `corner_tris`, paired with the face each triangle belongs to.
pub(super) fn corner_tris_with_faces(geo: &Geo) -> Result<(Vec<[usize; 3]>, Vec<usize>)> {
    let mut out = Vec::new();
    let mut faces = Vec::new();
    let mut local = Vec::new();
    for face in 0..geo.face_count() {
        let range = geo.face(face);
        let count = range.len();
        let point = |i: usize| geo.positions[geo.corner_verts[range.start + i] as usize];
        if !super::geometry::corner_tris::corner_tris(count, point, &mut local) {
            bail!("unsupported face triangulation");
        }
        for tri in &local {
            out.push([
                range.start + tri[0],
                range.start + tri[1],
                range.start + tri[2],
            ]);
            faces.push(face);
        }
    }
    Ok((out, faces))
}

fn area_tri_v3(v1: [f32; 3], v2: [f32; 3], v3: [f32; 3]) -> f32 {
    let n1 = [v1[0] - v2[0], v1[1] - v2[1], v1[2] - v2[2]];
    let n2 = [v2[0] - v3[0], v2[1] - v3[1], v2[2] - v3[2]];
    let n = [
        n1[1] * n2[2] - n1[2] * n2[1],
        n1[2] * n2[0] - n1[0] * n2[2],
        n1[0] * n2[1] - n1[1] * n2[0],
    ];
    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    len * 0.5
}

fn mix3_vec(w: [f32; 3], v0: [f32; 3], v1: [f32; 3], v2: [f32; 3]) -> [f32; 3] {
    let mut out = [0.0f32; 3];
    for k in 0..3 {
        out[k] = w[0] * v0[k] + w[1] * v1[k] + w[2] * v2[k];
    }
    out
}

fn mix3_data(w: [f32; 3], v0: &Data, i0: usize, i1: usize, i2: usize) -> Data {
    let g = |data: &Data, idx: usize| -> Data {
        match data {
            Data::Bool(v) => Data::Bool(vec![v[idx]]),
            Data::Int(v) => Data::Int(vec![v[idx]]),
            Data::Float(v) => Data::Float(vec![v[idx]]),
            Data::Vector(v) => Data::Vector(vec![v[idx]]),
            Data::Color(v) => Data::Color(vec![v[idx]]),
        }
    };
    let a = g(v0, i0);
    let b = g(v0, i1);
    let c = g(v0, i2);
    match (&a, &b, &c) {
        (Data::Bool(a), Data::Bool(b), Data::Bool(c)) => {
            let x = f32::from(u8::from(a[0]));
            let y = f32::from(u8::from(b[0]));
            let z = f32::from(u8::from(c[0]));
            Data::Bool(vec![w[0] * x + w[1] * y + w[2] * z >= 0.5])
        }
        (Data::Int(a), Data::Int(b), Data::Int(c)) => {
            let x = w[0] * a[0] as f32 + w[1] * b[0] as f32 + w[2] * c[0] as f32;
            Data::Int(vec![round_i32(x)])
        }
        (Data::Float(a), Data::Float(b), Data::Float(c)) => {
            Data::Float(vec![w[0] * a[0] + w[1] * b[0] + w[2] * c[0]])
        }
        (Data::Vector(a), Data::Vector(b), Data::Vector(c)) => {
            Data::Vector(vec![mix3_vec(w, a[0], b[0], c[0])])
        }
        (Data::Color(a), Data::Color(b), Data::Color(c)) => Data::Color(vec![std::array::from_fn(
            |k| w[0] * a[0][k] + w[1] * b[0][k] + w[2] * c[0][k],
        )]),
        _ => unreachable!(),
    }
}

fn round_i32(x: f32) -> i32 {
    // C++ `std::round`: halfway cases away from zero.
    if x >= 0.0 {
        (x + 0.5).floor() as i32
    } else {
        (x - 0.5).ceil() as i32
    }
}

pub(super) struct PointSample {
    pub positions: Vec<[f32; 3]>,
    pub bary: Vec<[f32; 3]>,
    pub tri: Vec<usize>,
}

/// `calc_tri_point_offsets`, `sample_bary_coords`, Poisson elimination.
pub(super) fn sample_points(
    geo: &Geo,
    densities: Option<&[f32]>,
    constant_density: Option<f32>,
    seed: i32,
    poisson: Option<(f32, &[f32])>,
) -> Result<Option<PointSample>> {
    let tris = corner_tris(geo)?;
    let mut counts = Vec::with_capacity(tris.len());
    let seed_u = seed as u32;
    for (tri_i, tri) in tris.iter().enumerate() {
        let density = match (densities, constant_density) {
            (Some(d), _) => (d[tri[0]] + d[tri[1]] + d[tri[2]]) / 3.0f32,
            (None, Some(d)) => d,
            _ => bail!("missing density"),
        };
        let area = area_tri_v3(
            geo.positions[geo.corner_verts[tri[0]] as usize],
            geo.positions[geo.corner_verts[tri[1]] as usize],
            geo.positions[geo.corner_verts[tri[2]] as usize],
        );
        let tri_seed = node_noise::hash2(tri_i as u32, seed_u);
        let mut rng = Rng::new(tri_seed);
        counts.push(rng.round_probabilistic(area * density));
    }
    let total: usize = counts.iter().map(|&c| c.max(0) as usize).sum();
    if total == 0 {
        return Ok(None);
    }
    let mut positions = Vec::with_capacity(total);
    let mut bary = Vec::with_capacity(total);
    let mut tri_indices = Vec::with_capacity(total);
    for (tri_i, tri) in tris.iter().enumerate() {
        let count = counts[tri_i].max(0) as usize;
        if count == 0 {
            continue;
        }
        let v0 = geo.positions[geo.corner_verts[tri[0]] as usize];
        let v1 = geo.positions[geo.corner_verts[tri[1]] as usize];
        let v2 = geo.positions[geo.corner_verts[tri[2]] as usize];
        let tri_seed = node_noise::hash2(tri_i as u32, seed_u);
        let mut rng = Rng::new(tri_seed);
        rng.skip(1);
        for _ in 0..count {
            let b = rng.barycentric();
            positions.push(mix3_vec(b, v0, v1, v2));
            bary.push(b);
            tri_indices.push(tri_i);
        }
    }
    if let Some((min_dist, density_factors)) = poisson
        && min_dist > 0.0
    {
        let radius_sq = min_dist * min_dist;
        let mut mask = vec![false; positions.len()];
        for i in 0..positions.len() {
            if mask[i] {
                continue;
            }
            let p = positions[i];
            for (j, q) in positions.iter().enumerate() {
                let dx = p[0] - q[0];
                let dy = p[1] - q[1];
                let dz = p[2] - q[2];
                let d2 = dx * dx + dy * dy + dz * dz;
                if j != i && d2 <= radius_sq {
                    mask[j] = true;
                }
            }
        }
        // Keep the mask for the density pass; moved below.
        let mut elim = mask;
        for i in 0..positions.len() {
            if elim[i] {
                continue;
            }
            let tri = tris[tri_indices[i]];
            let b = bary[i];
            let v0 = density_factors[tri[0]];
            let v1 = density_factors[tri[1]];
            let v2 = density_factors[tri[2]];
            let probability = v0 * b[0] + v1 * b[1] + v2 * b[2];
            let hash = node_noise::hash_float_to_float3(b);
            if hash > probability {
                elim[i] = true;
            }
        }
        for i in (0..positions.len()).rev() {
            if elim[i] {
                let last = positions.len() - 1;
                positions.swap(i, last);
                positions.pop();
                let last = bary.len() - 1;
                bary.swap(i, last);
                bary.pop();
                let last = tri_indices.len() - 1;
                tri_indices.swap(i, last);
                tri_indices.pop();
            }
        }
        if positions.is_empty() {
            return Ok(None);
        }
    }
    Ok(Some(PointSample {
        positions,
        bary,
        tri: tri_indices,
    }))
}

fn is_mesh_builtin(name: &str) -> bool {
    matches!(
        name,
        "position"
            | "material_index"
            | ".edge_verts"
            | ".corner_vert"
            | ".corner_edge"
            | "sharp_face"
            | "sharp_edge"
    )
}

fn is_pointcloud_builtin(name: &str) -> bool {
    matches!(name, "position" | "radius")
}

pub(super) fn normal_domain(geo: &Geo) -> Result<u8> {
    if geo.face_count() == 0 {
        return Ok(0);
    }
    let all = |name: &str, domain: Domain, count: usize| -> Result<bool> {
        match geo.attr(name) {
            Some(Attr {
                domain: d,
                data: Data::Bool(v),
                ..
            }) if *d == domain => Ok(!v.is_empty() && v.iter().all(|&b| b)),
            Some(Attr {
                domain: d,
                data: Data::Bool(_),
                ..
            }) if *d == domain => Ok(false),
            Some(_) => bail!("unsupported sharpness attribute"),
            None => {
                let _ = count;
                Ok(false)
            }
        }
    };
    if all("sharp_face", Domain::Face, geo.face_count())? {
        return Ok(1);
    }
    if all("sharp_edge", Domain::Edge, geo.edges.len())? {
        return Ok(1);
    }
    let faces_any = match geo.attr("sharp_face") {
        Some(Attr {
            data: Data::Bool(v),
            ..
        }) => v.iter().any(|&b| b),
        _ => false,
    };
    let edges_any = match geo.attr("sharp_edge") {
        Some(Attr {
            data: Data::Bool(v),
            ..
        }) => v.iter().any(|&b| b),
        _ => false,
    };
    if !faces_any && !edges_any {
        Ok(0)
    } else {
        Ok(2)
    }
}

pub(super) struct DistributeOutput {
    pub geo: Geo,
}

pub(super) fn build_cloud(
    mesh: &Geo,
    sample: &PointSample,
    seed: i32,
    normal_attr: Option<&str>,
) -> Result<DistributeOutput> {
    let n = sample.positions.len();
    let (tris, tri_faces) = corner_tris_with_faces(mesh)?;
    let mut attrs = Vec::new();
    attrs.push(Attr {
        name: "radius".into(),
        domain: Domain::Point,
        data: Data::Float(vec![0.05; n]),
        storage: Storage::Single,
    });
    for attr in &mesh.attrs {
        if attr.domain == Domain::Edge {
            continue;
        }
        let name = attr.name.as_str();
        if is_mesh_builtin(name) && !is_pointcloud_builtin(name) {
            continue;
        }
        if name == "position" || name == ".select_vert" {
            continue;
        }
        let dst_name = if name == ".select_poly" {
            ".selection"
        } else {
            name
        };
        if attr.storage == Storage::Single {
            let value = match attr.data.kind() {
                Kind::Bool => Data::Bool(vec![
                    match &attr.data {
                        Data::Bool(v) => v.first().copied().unwrap_or(false),
                        _ => false,
                    };
                    n
                ]),
                Kind::Int => Data::Int(vec![
                    match &attr.data {
                        Data::Int(v) => v.first().copied().unwrap_or(0),
                        _ => 0,
                    };
                    n
                ]),
                Kind::Float => Data::Float(vec![
                    match &attr.data {
                        Data::Float(v) => v.first().copied().unwrap_or(0.0),
                        _ => 0.0,
                    };
                    n
                ]),
                Kind::Vector => Data::Vector(vec![
                    match &attr.data {
                        Data::Vector(v) => v.first().copied().unwrap_or([0.0; 3]),
                        _ => [0.0; 3],
                    };
                    n
                ]),
                Kind::Color => Data::Color(vec![
                    match &attr.data {
                        Data::Color(v) => v.first().copied().unwrap_or([0.0; 4]),
                        _ => [0.0; 4],
                    };
                    n
                ]),
            };
            attrs.push(Attr {
                name: dst_name.to_owned(),
                domain: Domain::Point,
                data: value,
                storage: Storage::Single,
            });
            continue;
        }
        let kind = attr.data.kind();
        let mut out: Vec<Data> = Vec::with_capacity(n);
        for i in 0..n {
            let tri = tris[sample.tri[i]];
            let (i0, i1, i2) = match attr.domain {
                Domain::Point => (
                    mesh.corner_verts[tri[0]] as usize,
                    mesh.corner_verts[tri[1]] as usize,
                    mesh.corner_verts[tri[2]] as usize,
                ),
                Domain::Corner => (tri[0], tri[1], tri[2]),
                Domain::Face => {
                    let f = tri_faces[sample.tri[i]];
                    (f, f, f)
                }
                Domain::Edge | Domain::Curve | Domain::Instance => bail!("edge attribute sampled"),
            };
            out.push(mix3_data(sample.bary[i], &attr.data, i0, i1, i2));
        }
        let data = match kind {
            Kind::Bool => Data::Bool(
                out.iter()
                    .map(|d| match d {
                        Data::Bool(v) => v[0],
                        _ => false,
                    })
                    .collect(),
            ),
            Kind::Int => Data::Int(
                out.iter()
                    .map(|d| match d {
                        Data::Int(v) => v[0],
                        _ => 0,
                    })
                    .collect(),
            ),
            Kind::Float => Data::Float(
                out.iter()
                    .map(|d| match d {
                        Data::Float(v) => v[0],
                        _ => 0.0,
                    })
                    .collect(),
            ),
            Kind::Vector => Data::Vector(
                out.iter()
                    .map(|d| match d {
                        Data::Vector(v) => v[0],
                        _ => [0.0; 3],
                    })
                    .collect(),
            ),
            Kind::Color => Data::Color(
                out.iter()
                    .map(|d| match d {
                        Data::Color(v) => v[0],
                        _ => [0.0; 4],
                    })
                    .collect(),
            ),
        };
        attrs.push(Attr {
            name: dst_name.to_owned(),
            domain: Domain::Point,
            data,
            storage: Storage::Array,
        });
    }
    // id attribute
    let ids: Vec<i32> = (0..n)
        .map(|i| {
            let tri_i = sample.tri[i];
            let h = node_noise::hash_float3(sample.bary[i]);
            node_noise::hash2(h, tri_i as u32) as i32
        })
        .collect();
    if let Some(existing) = attrs.iter_mut().find(|a| a.name == "id") {
        existing.data = Data::Int(ids);
        existing.storage = Storage::Array;
    } else {
        attrs.push(Attr {
            name: "id".into(),
            domain: Domain::Point,
            data: Data::Int(ids),
            storage: Storage::Array,
        });
    }
    // Normal output
    if let Some(normal_name) = normal_attr {
        let domain = normal_domain(mesh)?;
        let normals = match domain {
            0 => {
                let vert_normals = mesh.vert_normals();
                sample
                    .bary
                    .iter()
                    .enumerate()
                    .map(|(i, &b)| {
                        let tri = tris[sample.tri[i]];
                        let v0 = vert_normals[mesh.corner_verts[tri[0]] as usize];
                        let v1 = vert_normals[mesh.corner_verts[tri[1]] as usize];
                        let v2 = vert_normals[mesh.corner_verts[tri[2]] as usize];
                        mesh_nodes::normalize(mix3_vec(b, v0, v1, v2))
                    })
                    .collect::<Vec<_>>()
            }
            1 => {
                let face_normals = mesh.face_normals();
                sample
                    .tri
                    .iter()
                    .map(|&tri_i| face_normals[tri_faces[tri_i]])
                    .collect::<Vec<_>>()
            }
            _ => bail!("unsupported mesh normal domain"),
        };
        attrs.push(Attr {
            name: normal_name.to_owned(),
            domain: Domain::Point,
            data: Data::Vector(normals),
            storage: Storage::Array,
        });
    }
    let _ = seed;
    Ok(DistributeOutput {
        geo: Geo {
            positions: sample.positions.clone(),
            cloud: true,
            attrs,
            complete: true,
            ..Geo::default()
        },
    })
}

pub(super) fn ensure_mesh(geo: &Geo) -> Result<()> {
    ensure!(
        geo.instances.is_none() && !geo.cloud,
        "unsupported distribute input"
    );
    Ok(())
}
