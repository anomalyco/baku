use anyhow::{Context, Result, bail, ensure};
use glam::{Mat4, Vec2, Vec3};
use serde::Deserialize;
use std::path::Path;

pub(super) struct Face {
    pub pos: [Vec3; 3],
    pub uv: [Vec2; 3],
    pub weight: [f32; 3],
    pub normal: Vec3,
    pub selected: bool,
    pub chart: usize,
}

pub struct Mesh(pub(super) Vec<Face>);

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct Buffers {
    positions: Vec<[f32; 3]>,
    #[serde(default)]
    uvs: Vec<[f32; 2]>,
    triangles: Vec<[usize; 3]>,
    #[serde(default)]
    weights: Vec<f32>,
    #[serde(default)]
    materials: Vec<String>,
}
impl Mesh {
    /// Indexed, seam-split triangle buffers from an in-process scene.
    pub fn from_buffers(
        positions: Vec<[f32; 3]>,
        uvs: Vec<[f32; 2]>,
        triangles: Vec<[usize; 3]>,
    ) -> Result<Self> {
        let mut mesh = Self(Vec::new());
        mesh.append(
            Buffers {
                positions,
                uvs,
                triangles,
                ..Default::default()
            },
            None,
        )?;
        ensure!(
            mesh.0.iter().any(|f| f.selected),
            "no selected faces with UVs"
        );
        Ok(mesh)
    }

    pub fn load(path: &Path, material: Option<&str>) -> Result<Self> {
        Self::load_with(path, material, &|p| Ok(std::fs::read(p)?))
    }
    pub fn load_with(
        path: &Path,
        material: Option<&str>,
        read: &super::Reader<'_>,
    ) -> Result<Self> {
        ensure!(
            material.is_none_or(|m| !m.is_empty()),
            "material name cannot be empty"
        );
        let mut mesh = Self(Vec::new());
        match path
            .extension()
            .and_then(|x| x.to_str())
            .unwrap_or("")
            .to_ascii_lowercase()
            .as_str()
        {
            "json" => mesh.append(serde_json::from_slice(&read(path)?)?, material)?,
            "obj" => {
                let data = read(path)?;
                let dir = path.parent().unwrap_or(Path::new("."));
                let denied = std::cell::RefCell::new(None);
                let (objects, mats) = tobj::load_obj_buf(
                    &mut data.as_slice(),
                    &tobj::LoadOptions {
                        triangulate: true,
                        ignore_lines: true,
                        ignore_points: true,
                        single_index: true,
                    },
                    |mtl| match read(&dir.join(mtl)) {
                        Ok(data) => tobj::load_mtl_buf(&mut data.as_slice()),
                        Err(error) => {
                            *denied.borrow_mut() = Some(error);
                            Err(tobj::LoadError::OpenFileFailed)
                        }
                    },
                )?;
                if let Some(e) = denied.into_inner() {
                    return Err(e);
                }
                let mats = mats?;
                for obj in objects {
                    let m = obj.mesh;
                    let name = m
                        .material_id
                        .and_then(|i| mats.get(i))
                        .map(|m| m.name.clone())
                        .unwrap_or_default();
                    mesh.append(
                        Buffers {
                            positions: m
                                .positions
                                .as_chunks::<3>()
                                .0
                                .iter()
                                .map(|v| [v[0], v[1], v[2]])
                                .collect(),
                            uvs: m
                                .texcoords
                                .as_chunks::<2>()
                                .0
                                .iter()
                                .map(|v| [v[0], v[1]])
                                .collect(),
                            triangles: m
                                .indices
                                .as_chunks::<3>()
                                .0
                                .iter()
                                .map(|v| [v[0] as usize, v[1] as usize, v[2] as usize])
                                .collect(),
                            materials: vec![name; m.indices.len() / 3],
                            ..Default::default()
                        },
                        material,
                    )?;
                }
            }
            "glb" => {
                let glb = gltf::Gltf::from_slice(&read(path)?)?;
                let data = glb
                    .blob
                    .as_deref()
                    .context("expected embedded GLB buffers")?;
                let scene = glb
                    .default_scene()
                    .or_else(|| glb.scenes().next())
                    .context("missing scene")?;
                let mut queue: Vec<_> = scene.nodes().map(|n| (n, Mat4::IDENTITY)).collect();
                let mut seen = std::collections::HashSet::new();
                while let Some((node, parent)) = queue.pop() {
                    ensure!(seen.insert(node.index()), "repeated GLB node");
                    let transform = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
                    queue.extend(node.children().map(|child| (child, transform)));
                    let Some(m) = node.mesh() else { continue };
                    for p in m.primitives() {
                        ensure!(
                            p.mode() == gltf::mesh::Mode::Triangles,
                            "only GLB triangles supported"
                        );
                        let reader = p.reader(|b| (b.index() == 0).then_some(data));
                        let positions: Vec<_> = reader
                            .read_positions()
                            .context("missing POSITION")?
                            .map(|v| transform.transform_point3(Vec3::from_array(v)).to_array())
                            .collect();
                        let uvs = reader
                            .read_tex_coords(0)
                            .map(|uv| uv.into_f32().map(|[u, v]| [u, 1. - v]).collect())
                            .unwrap_or_default();
                        let indices = if p.indices().is_some() {
                            reader
                                .read_indices()
                                .context("bad GLB indices")?
                                .into_u32()
                                .map(|i| i as usize)
                                .collect()
                        } else {
                            (0..positions.len()).collect::<Vec<_>>()
                        };
                        ensure!(indices.len() % 3 == 0, "incomplete triangle");
                        let flip = transform.determinant() < 0.;
                        let triangles = indices
                            .as_chunks::<3>()
                            .0
                            .iter()
                            .map(|v| {
                                if flip {
                                    [v[0], v[2], v[1]]
                                } else {
                                    [v[0], v[1], v[2]]
                                }
                            })
                            .collect();
                        let name = p.material().name().unwrap_or("");
                        mesh.append(
                            Buffers {
                                positions,
                                uvs,
                                triangles,
                                materials: vec![name.to_owned(); indices.len() / 3],
                                ..Default::default()
                            },
                            material,
                        )?;
                    }
                }
            }
            _ => bail!("expected a .glb, .obj or .json mesh"),
        }
        ensure!(
            mesh.0.iter().any(|f| f.selected),
            "no selected faces with UVs"
        );
        Ok(mesh)
    }
    fn append(&mut self, b: Buffers, material: Option<&str>) -> Result<()> {
        let n = b.positions.len();
        ensure!(
            b.positions.iter().flatten().all(|v| v.is_finite())
                && b.uvs.iter().flatten().all(|v| v.is_finite()),
            "non-finite mesh"
        );
        ensure!(
            b.uvs.is_empty() || b.uvs.len() == n,
            "expected one UV per vertex"
        );
        ensure!(
            b.weights.is_empty()
                || b.weights.len() == n && b.weights.iter().all(|v| (0.0..=1.).contains(v)),
            "expected vertex weights in 0..1"
        );
        ensure!(
            b.materials.is_empty() || b.materials.len() == b.triangles.len(),
            "expected one material per triangle"
        );
        // A chart requires a shared mesh edge with matching UVs, not
        // just nearby raster pixels. OBJ single-index and glTF already
        // split vertices at UV discontinuities. Never join separate primitives.
        let start = self.0.len();
        let mut parent = Vec::new();
        let mut edges = std::collections::HashMap::new();
        fn root(parent: &mut [usize], mut i: usize) -> usize {
            while parent[i] != i {
                parent[i] = parent[parent[i]];
                i = parent[i]
            }
            i
        }
        for (i, idx) in b.triangles.into_iter().enumerate() {
            ensure!(
                idx.iter().all(|&v| v < n),
                "triangle index outside positions"
            );
            let pos = idx.map(|v| Vec3::from_array(b.positions[v]));
            let uv = idx.map(|v| Vec2::from_array(b.uvs.get(v).copied().unwrap_or_default()));
            let normal = (pos[1] - pos[0]).cross(pos[2] - pos[0]).normalize_or_zero();
            ensure!(
                normal.is_finite()
                    && pos.iter().all(|v| v.abs().max_element() < 1e17)
                    && uv.iter().all(|v| v.abs().max_element() < 1e12),
                "mesh coordinates out of range"
            );
            let weight = idx.map(|v| b.weights.get(v).copied().unwrap_or(1.));
            // Reject singular UVs before screen-space rounding can give
            // them area. Their world-space triangles still occlude.
            let uv_area = (uv[1] - uv[0]).perp_dot(uv[2] - uv[0]);
            let selected = uv_area.abs() > 1e-12
                && weight.iter().any(|&w| w > 0.)
                && material
                    .is_none_or(|m| b.materials.get(i).is_some_and(|s| !s.is_empty() && s == m));
            if normal != Vec3::ZERO {
                let id = parent.len();
                parent.push(id);
                if selected {
                    for j in 0..3 {
                        let a = idx[j];
                        let c = idx[(j + 1) % 3];
                        let key = (a.min(c), a.max(c));
                        if let Some(&other) = edges.get(&key) {
                            let l = root(&mut parent, id);
                            let r = root(&mut parent, other);
                            parent[l.max(r)] = l.min(r);
                        } else {
                            edges.insert(key, id);
                        }
                    }
                }
                self.0.push(Face {
                    chart: 0,
                    pos,
                    uv,
                    weight,
                    normal,
                    selected,
                });
            }
        }
        for (id, t) in self.0[start..].iter_mut().enumerate() {
            t.chart = start + root(&mut parent, id);
        }
        Ok(())
    }
}
