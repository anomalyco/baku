//! Lossless bridge between BSG evaluated meshes and the geometry-node
//! evaluator. Geometry-node topology may carry n-gons and per-vertex normals;
//! BSG is triangle based with optional per-corner normals and UVs. The upper
//! adapter only splits vertices when corner data actually differs, so a
//! modifier stack that preserves topology keeps every vertex, attribute and
//! index. Evaluated meshes are published as ordinary BSG revisions.

use anyhow::{Context, Result, anyhow, bail, ensure};
use ba_geonodes_gpu::{
    Engine, Mat4, Mesh as GeoMesh, Modifier, NodeGraph, SocketValue, Topology, Vec2, Vec3, Vec4,
};
use ba_data_abi::scene_graph::{Affine, Entity, Id, MaterialGraph, Mesh as BsgMesh, NULL, Scene, Snapshot};
use std::collections::HashMap;
use std::sync::Arc;

type CornerNormal = [f32; 3];
type CornerUv = [f32; 2];

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct CornerKey {
    vertex: u32,
    normal: [u32; 3],
    uv: [u32; 2],
}

struct Source<'a> {
    mesh: &'a BsgMesh,
    original_vertex: Vec<usize>,
    base_vertex_count: usize,
    base_triangles: Vec<[u32; 3]>,
}

struct Downloaded {
    positions: Vec<Vec4>,
    normals: Vec<Vec4>,
    uvs: Vec<Vec2>,
    materials: Vec<u32>,
    smooth: Vec<u32>,
}

fn normal_bits(normal: CornerNormal) -> [u32; 3] {
    normal.map(|value| if value == 0.0 { 0 } else { value.to_bits() })
}

fn uv_bits(uv: CornerUv) -> [u32; 2] {
    uv.map(|value| if value == 0.0 { 0 } else { value.to_bits() })
}

fn triangle_list(topology: &Topology) -> Result<Vec<[u32; 3]>> {
    let mut out = Vec::with_capacity(topology.indices.len() / 3);
    for face in topology.faces() {
        ensure!(
            face.len() >= 3,
            "geometry face must have at least 3 vertices"
        );
        for pair in face[1..].windows(2) {
            out.push([face[0], pair[0], pair[1]]);
        }
    }
    Ok(out)
}

fn unit(n: [f32; 3]) -> [f32; 3] {
    glam::DVec3::from_array(n.map(f64::from))
        .try_normalize()
        .unwrap_or(glam::DVec3::Z)
        .as_vec3()
        .to_array()
}

fn as_bsg_vertices(positions: &[Vec4]) -> Vec<[f32; 3]> {
    positions.iter().map(|p| [p.x, p.y, p.z]).collect()
}

/// Expand a BSG mesh into a geometry-node mesh. Corner normals and UVs are
/// kept exactly; when they vary within a vertex the vertex is split using a
/// stable (vertex, normal, uv) key so loose vertices stay present.
fn upper_mesh(engine: &Engine, src: &BsgMesh) -> Result<(GeoMesh, Vec<usize>)> {
    let vertex_count = src.positions.len();
    let triangle_count = src.indices.len();
    ba_geonodes_gpu::check_size(vertex_count)?;
    ba_geonodes_gpu::check_size(triangle_count)?;
    for &[a, b, c] in &src.indices {
        ensure!(
            (a as usize) < vertex_count
                && (b as usize) < vertex_count
                && (c as usize) < vertex_count,
            "mesh index out of range"
        );
    }
    ensure!(
        src.positions
            .iter()
            .flatten()
            .all(|value| value.is_finite()),
        "non-finite mesh position"
    );
    if !src.normals.is_empty() {
        let expected = if src.corner_normals {
            triangle_count * 3
        } else {
            vertex_count
        };
        ensure!(
            src.normals.len() == expected,
            "normal count {} does not match expected {expected}",
            src.normals.len()
        );
        ensure!(
            src.normals.iter().flatten().all(|value| value.is_finite()),
            "non-finite mesh normal"
        );
    }
    if !src.uv.is_empty() {
        ensure!(
            src.uv.len() == triangle_count * 3,
            "uv count {} does not match corner count {}",
            src.uv.len(),
            triangle_count * 3
        );
        ensure!(
            src.uv.iter().flatten().all(|value| value.is_finite()),
            "non-finite mesh uv"
        );
    }
    ensure!(
        src.tri_material.is_empty() || src.tri_material.len() == triangle_count,
        "material count does not match triangle count"
    );
    ensure!(
        src.tri_flags.is_empty() || src.tri_flags.len() == triangle_count,
        "triangle flag count does not match triangle count"
    );

    let fallback_normals: Vec<CornerNormal> = if src.normals.is_empty() {
        let positions: Vec<Vec3> = src
            .positions
            .iter()
            .map(|p| Vec3::new(p[0], p[1], p[2]))
            .collect();
        let indices: Vec<u32> = src.indices.iter().flatten().copied().collect();
        let face_offsets: Vec<u32> = (0..=triangle_count as u32).map(|i| i * 3).collect();
        let topology = Topology {
            indices,
            face_offsets,
        };
        let temp = GeoMesh::new(&Engine::cpu(), &positions, topology, &[])?;
        temp.normals
            .cpu()?
            .iter()
            .map(|normal| [normal.x, normal.y, normal.z])
            .collect()
    } else {
        Vec::new()
    };

    let normal_at = |corner: usize, vertex: usize| -> CornerNormal {
        if src.normals.is_empty() {
            fallback_normals[vertex]
        } else if src.corner_normals {
            src.normals[corner]
        } else {
            src.normals[vertex]
        }
    };
    let uv_at = |corner: usize| -> CornerUv {
        if src.uv.is_empty() {
            [0.0, 0.0]
        } else {
            src.uv[corner]
        }
    };

    let mut vertex_normals: Vec<Option<CornerNormal>> = vec![None; vertex_count];
    let mut vertex_uvs: Vec<Option<CornerUv>> = vec![None; vertex_count];
    let mut consistent = true;
    for (tri, triangle) in src.indices.iter().enumerate() {
        for (j, &vertex) in triangle.iter().enumerate() {
            let corner = tri * 3 + j;
            let v = vertex as usize;
            let normal = normal_at(corner, v);
            match vertex_normals[v] {
                Some(previous) if normal_bits(previous) != normal_bits(normal) => {
                    consistent = false;
                }
                Some(_) => {}
                None => vertex_normals[v] = Some(normal),
            }
            let uv = uv_at(corner);
            match vertex_uvs[v] {
                Some(previous) if uv_bits(previous) != uv_bits(uv) => {
                    consistent = false;
                }
                Some(_) => {}
                None => vertex_uvs[v] = Some(uv),
            }
        }
    }

    let mut positions3: Vec<Vec3> = Vec::new();
    let mut normals3: Vec<Vec3> = Vec::new();
    let mut uvs2: Vec<Vec2> = Vec::new();
    let mut indices3: Vec<u32> = Vec::with_capacity(triangle_count * 3);
    let original_vertex: Vec<usize> = if consistent {
        positions3.extend(src.positions.iter().map(|p| Vec3::from_array(*p)));
        for v in 0..vertex_count {
            let normal = vertex_normals[v]
                .or_else(|| {
                    if src.normals.is_empty() {
                        Some(fallback_normals[v])
                    } else if src.corner_normals {
                        None
                    } else {
                        Some(src.normals[v])
                    }
                })
                .unwrap_or([0.0, 0.0, 1.0]);
            normals3.push(Vec3::from_array(normal));
            uvs2.push(vertex_uvs[v].map(Vec2::from_array).unwrap_or(Vec2::ZERO));
        }
        indices3.extend(src.indices.iter().flatten().copied());
        (0..vertex_count).collect()
    } else {
        let mut map = HashMap::<CornerKey, u32>::new();
        let mut referenced = vec![false; vertex_count];
        let mut remap: Vec<usize> = Vec::new();
        for (tri, triangle) in src.indices.iter().enumerate() {
            for (j, &vertex) in triangle.iter().enumerate() {
                let corner = tri * 3 + j;
                let v = vertex as usize;
                referenced[v] = true;
                let normal = normal_at(corner, v);
                let uv = uv_at(corner);
                let key = CornerKey {
                    vertex,
                    normal: normal_bits(normal),
                    uv: uv_bits(uv),
                };
                let index = if let Some(&index) = map.get(&key) {
                    index
                } else {
                    ba_geonodes_gpu::check_size(positions3.len() + 1)?;
                    let index = positions3.len() as u32;
                    positions3.push(Vec3::from_array(src.positions[v]));
                    normals3.push(Vec3::from_array(normal));
                    uvs2.push(Vec2::from_array(uv));
                    remap.push(v);
                    map.insert(key, index);
                    index
                };
                indices3.push(index);
            }
        }
        for (v, &was_referenced) in referenced.iter().enumerate() {
            if was_referenced {
                continue;
            }
            positions3.push(Vec3::from_array(src.positions[v]));
            let normal = if src.normals.is_empty() {
                fallback_normals[v]
            } else if src.corner_normals {
                [0.0, 0.0, 1.0]
            } else {
                src.normals[v]
            };
            normals3.push(Vec3::from_array(normal));
            uvs2.push(Vec2::ZERO);
            remap.push(v);
        }
        remap
    };

    let face_offsets: Vec<u32> = (0..=triangle_count as u32).map(|i| i * 3).collect();
    let topology = Topology {
        indices: indices3,
        face_offsets,
    };
    let materials = if src.tri_material.is_empty() {
        vec![0u32; triangle_count]
    } else {
        src.tri_material.clone()
    };
    let smooth: Vec<u32> = if src.tri_flags.is_empty() {
        vec![1; triangle_count]
    } else {
        src.tri_flags
            .iter()
            .map(|&flag| u32::from(flag & 1))
            .collect()
    };
    ba_geonodes_gpu::check_size(positions3.len())?;
    let positions4: Vec<Vec4> = positions3
        .iter()
        .map(|p| Vec4::new(p.x, p.y, p.z, 1.0))
        .collect();
    let normals4: Vec<Vec4> = normals3
        .iter()
        .map(|normal| Vec4::new(normal.x, normal.y, normal.z, 0.0))
        .collect();
    let indices_buf = engine.upload(&topology.indices)?;
    let face_offsets_buf = engine.upload(&topology.face_offsets)?;
    Ok((
        GeoMesh {
            positions: engine.upload(&positions4)?,
            normals: engine.upload(&normals4)?,
            uvs: engine.upload(&uvs2)?,
            topology: Arc::new(topology),
            indices: indices_buf,
            face_offsets: face_offsets_buf,
            materials: engine.upload(&materials)?,
            smooth: engine.upload(&smooth)?,
        },
        original_vertex,
    ))
}

#[allow(clippy::too_many_arguments)]
fn lower_parts(
    positions: &[Vec4],
    normals: &[Vec4],
    uvs: &[Vec2],
    topology: &Topology,
    materials: &[u32],
    smooth: &[u32],
    slots: Vec<Id>,
    corner_normals: bool,
) -> Result<BsgMesh> {
    let vertex_count = positions.len();
    ensure!(
        normals.len() == vertex_count,
        "normal count {} does not match vertex count {vertex_count}",
        normals.len()
    );
    ensure!(
        uvs.len() == vertex_count,
        "uv count {} does not match vertex count {vertex_count}",
        uvs.len()
    );
    let face_count = topology.face_count();
    ensure!(
        materials.len() == face_count,
        "material count {} does not match face count {face_count}",
        materials.len()
    );
    ensure!(
        smooth.len() == face_count,
        "smooth count {} does not match face count {face_count}",
        smooth.len()
    );

    let mut triangles = Vec::new();
    let mut tri_indices = Vec::with_capacity(topology.indices.len() / 3);
    let mut tri_material = Vec::with_capacity(face_count);
    let mut tri_flags = Vec::with_capacity(face_count);
    for (face_index, face) in topology.faces().enumerate() {
        ensure!(
            face.len() >= 3,
            "geometry face must have at least 3 vertices"
        );
        for &index in face {
            ensure!(
                (index as usize) < vertex_count,
                "geometry index {index} out of range for {vertex_count} vertices"
            );
        }
        crate::triangulate::checked_triangles(
            face.len(),
            |i| positions[face[i] as usize].truncate().to_array(),
            &mut triangles,
        )?;
        for tri in &triangles {
            let [a, b, c] = tri.map(|i| face[i]);
            ensure!(a != b && b != c && c != a, "duplicate vertex in triangle");
            tri_indices.push([a, b, c]);
            tri_material.push(materials[face_index]);
            tri_flags.push(u8::from(smooth[face_index] != 0));
        }
    }
    for &material in &tri_material {
        ensure!(
            (material as usize) < slots.len(),
            "material index {material} out of range for {} slots",
            slots.len()
        );
    }
    let positions_out = as_bsg_vertices(positions);
    ensure!(
        positions_out
            .iter()
            .flatten()
            .all(|value| value.is_finite()),
        "non-finite evaluated position"
    );
    ensure!(
        normals
            .iter()
            .all(|normal| normal.x.is_finite() && normal.y.is_finite() && normal.z.is_finite()),
        "non-finite evaluated normal"
    );
    ensure!(
        uvs.iter().all(|uv| uv.x.is_finite() && uv.y.is_finite()),
        "non-finite evaluated uv"
    );

    let mut normals_out: Vec<[f32; 3]> = Vec::new();
    let mut corner_normals_out = false;
    if !tri_flags.is_empty() && tri_flags.iter().all(|&flag| flag & 1 == 0) {
        // Flat shading is defined by winding, not interpolated vertex normals.
    } else if corner_normals && !tri_indices.is_empty() {
        corner_normals_out = true;
        for triangle in &tri_indices {
            for &index in triangle {
                let normal = normals[index as usize];
                normals_out.push([normal.x, normal.y, normal.z]);
            }
        }
    } else {
        normals_out = normals
            .iter()
            .map(|normal| [normal.x, normal.y, normal.z])
            .collect();
    }

    for n in &mut normals_out {
        *n = unit(*n);
    }
    let mut uv_out = Vec::with_capacity(tri_indices.len() * 3);
    for triangle in &tri_indices {
        for &index in triangle {
            let uv = uvs[index as usize];
            uv_out.push([uv.x, uv.y]);
        }
    }

    Ok(BsgMesh {
        positions: positions_out,
        indices: tri_indices,
        normals: normals_out,
        corner_normals: corner_normals_out,
        uv: uv_out,
        tri_material,
        tri_flags,
        attrs: Vec::new(),
        slots,
        author_topology: NULL,
        deform: NULL,
    })
}

/// Convert a CPU-resident evaluated geometry mesh into a BSG mesh.
pub fn lower_mesh(input: &GeoMesh, slots: Vec<Id>) -> Result<BsgMesh> {
    input.validate()?;
    let positions = input
        .positions
        .cpu()
        .map_err(|_| anyhow!("lower_mesh requires a CPU-resident mesh"))?;
    let normals = input
        .normals
        .cpu()
        .map_err(|_| anyhow!("lower_mesh requires a CPU-resident mesh"))?;
    let uvs = input
        .uvs
        .cpu()
        .map_err(|_| anyhow!("lower_mesh requires a CPU-resident mesh"))?;
    let materials = input
        .materials
        .cpu()
        .map_err(|_| anyhow!("lower_mesh requires a CPU-resident mesh"))?;
    let smooth = input
        .smooth
        .cpu()
        .map_err(|_| anyhow!("lower_mesh requires a CPU-resident mesh"))?;
    lower_parts(
        positions,
        normals,
        uvs,
        &input.topology,
        materials,
        smooth,
        slots,
        false,
    )
}

fn download(engine: &Engine, input: &GeoMesh) -> Result<Downloaded> {
    input.validate()?;
    let cpu = Engine::cpu();
    let engine = if input.positions.buffer().is_none() {
        &cpu
    } else {
        engine
    };
    Ok(Downloaded {
        positions: engine.download(&input.positions)?,
        normals: engine.download(&input.normals)?,
        uvs: engine.download(&input.uvs)?,
        materials: engine.download(&input.materials)?,
        smooth: engine.download(&input.smooth)?,
    })
}

fn scene_uses_id(scene: &Scene, id: Id) -> bool {
    scene.entities.contains_key(&id)
        || scene.meshes.contains_key(&id)
        || scene.materials.contains_key(&id)
        || scene.cameras.contains_key(&id)
        || scene.lights.contains_key(&id)
        || scene.cameras.values().any(|camera| camera.entity == id)
        || scene.lights.values().any(|light| light.entity == id)
        || scene.assets.0.contains_key(&id)
}

fn fresh_id(scene: &Scene, domain: &[u8], base: u64, entity: Id, tag: &[u8]) -> Result<Id> {
    for attempt in 0u64..1024 {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"ba-core/geonodes/v1\0");
        hasher.update(domain);
        hasher.update(&base.to_le_bytes());
        hasher.update(&entity);
        hasher.update(&(tag.len() as u64).to_le_bytes());
        hasher.update(tag);
        hasher.update(&attempt.to_le_bytes());
        let digest = hasher.finalize();
        let mut id = [0u8; 16];
        id.copy_from_slice(&digest.as_bytes()[..16]);
        if id != [0u8; 16] && !scene_uses_id(scene, id) {
            return Ok(id);
        }
    }
    bail!("unable to allocate a unique generated identifier")
}

fn ensure_material_slots(
    scene: &mut Scene,
    slots: &mut Vec<Id>,
    materials: &[u32],
    base: u64,
    entity: Id,
    tag: &[u8],
) -> Result<()> {
    let required = materials
        .iter()
        .map(|&index| index as usize + 1)
        .max()
        .unwrap_or(0);
    ensure!(
        required <= 4096,
        "material slot exceeds the BSG1 worker limit"
    );
    for index in slots.len()..required {
        let mut bytes = tag.to_vec();
        bytes.extend_from_slice(&(index as u64).to_le_bytes());
        let id = fresh_id(scene, b"material", base, entity, &bytes)?;
        scene
            .materials
            .insert(id, MaterialGraph::principled([0.8, 0.8, 0.8]));
        slots.push(id);
    }
    Ok(())
}

fn attribute_stride(format: u16) -> Result<usize> {
    let index = usize::from(format)
        .checked_sub(1)
        .ok_or_else(|| anyhow!("invalid attribute format {format}"))?;
    ba_data_abi::scene_graph::wire::RAW_STRIDES
        .get(index)
        .map(|&stride| stride as usize)
        .ok_or_else(|| anyhow!("invalid attribute format {format}"))
}

fn preserve_attributes(
    out: &mut BsgMesh,
    orig: &BsgMesh,
    original_vertex: &[usize],
    topology_same: bool,
    scene: &mut Scene,
    snapshot: &Snapshot,
) -> Result<()> {
    let orig_v = orig.positions.len();
    let out_v = out.positions.len();
    let identity = original_vertex.len() == orig_v
        && original_vertex
            .iter()
            .enumerate()
            .all(|(i, &vertex)| i == vertex);
    let mut attrs = Vec::new();
    for mut attr in orig.attrs.clone() {
        match attr.domain {
            1 if topology_same && out_v == original_vertex.len() => {
                if identity && out_v == orig_v {
                    attr.count = out_v as u64;
                    attrs.push(attr);
                } else {
                    let stride = attribute_stride(attr.format)?;
                    let source_count = usize::try_from(attr.count)?;
                    ensure!(
                        original_vertex.iter().all(|&vertex| vertex < source_count),
                        "vertex attribute mapping out of range"
                    );
                    let bytes = snapshot
                        .bytes(attr.data)
                        .ok_or_else(|| anyhow!("missing vertex attribute data"))?;
                    ensure!(
                        bytes.len() >= source_count.saturating_mul(stride),
                        "truncated vertex attribute data"
                    );
                    let mut data = Vec::with_capacity(out_v.saturating_mul(stride));
                    for &vertex in original_vertex {
                        let start = vertex * stride;
                        let end = start
                            .checked_add(stride)
                            .ok_or_else(|| anyhow!("attribute offset overflow"))?;
                        data.extend_from_slice(
                            bytes
                                .get(start..end)
                                .ok_or_else(|| anyhow!("truncated vertex attribute data"))?,
                        );
                    }
                    attr.data = scene.resources.raw(attr.format, data)?;
                    attr.count = out_v as u64;
                    attrs.push(attr);
                }
            }
            4 if topology_same && out.indices.len() == orig.indices.len() => {
                attr.count = (out.indices.len() as u64)
                    .checked_mul(3)
                    .ok_or_else(|| anyhow!("corner attribute count overflow"))?;
                attrs.push(attr);
            }
            5 if topology_same && out.indices.len() == orig.indices.len() => {
                attr.count = out.indices.len() as u64;
                attrs.push(attr);
            }
            _ => {}
        }
    }
    out.attrs = attrs;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn lower_evaluated(
    engine: &Engine,
    input: &GeoMesh,
    source: Option<&Source<'_>>,
    slots: Vec<Id>,
    scene: &mut Scene,
    snapshot: &Snapshot,
    base: u64,
    entity: Id,
    tag: &[u8],
) -> Result<BsgMesh> {
    let downloaded = download(engine, input)?;
    let mut slots = slots;
    ensure_material_slots(scene, &mut slots, &downloaded.materials, base, entity, tag)?;
    let corner_normals = source.is_some_and(|source| source.mesh.corner_normals);
    let mut out = lower_parts(
        &downloaded.positions,
        &downloaded.normals,
        &downloaded.uvs,
        &input.topology,
        &downloaded.materials,
        &downloaded.smooth,
        slots,
        corner_normals,
    )?;
    if let Some(source) = source {
        let orig = source.mesh;
        let topology_same =
            out.positions.len() == source.base_vertex_count && out.indices == source.base_triangles;
        if topology_same && orig.tri_flags.len() == out.tri_flags.len() {
            for (index, flag) in out.tri_flags.iter_mut().enumerate() {
                *flag = (orig.tri_flags[index] & !1) | (*flag & 1);
            }
        }
        if orig.uv.is_empty() && downloaded.uvs.iter().all(|uv| uv.x == 0.0 && uv.y == 0.0) {
            out.uv.clear();
        }
        // Collapse only the artificial seam splits whose evaluated positions
        // still agree. A displacement along split normals can separate them.
        if topology_same && source.original_vertex.len() != orig.positions.len() {
            let mut restored = vec![None; orig.positions.len()];
            let consistent = source
                .original_vertex
                .iter()
                .zip(&out.positions)
                .all(|(&index, &p)| restored[index].replace(p).is_none_or(|old| old == p));
            if consistent {
                out.positions = restored
                    .into_iter()
                    .collect::<Option<_>>()
                    .context("missing original vertex")?;
                out.indices.clone_from(&orig.indices);
                if !orig.corner_normals && !out.normals.is_empty() {
                    let mut welded = vec![None; orig.positions.len()];
                    let agree =
                        source
                            .original_vertex
                            .iter()
                            .zip(&out.normals)
                            .all(|(&i, &normal)| {
                                welded[i].replace(normal).is_none_or(|old| old == normal)
                            });
                    out.normals = if agree {
                        welded
                            .into_iter()
                            .collect::<Option<_>>()
                            .context("missing seam normal")?
                    } else {
                        // UV islands are not hard edges. Recompute on the
                        // welded connectivity, not on disconnected islands.
                        let points = out
                            .positions
                            .iter()
                            .copied()
                            .map(Vec3::from_array)
                            .collect::<Vec<_>>();
                        let topology = Topology {
                            indices: out.indices.as_flattened().to_vec(),
                            face_offsets: (0..=out.indices.len() as u32).map(|i| 3 * i).collect(),
                        };
                        GeoMesh::new(&Engine::cpu(), &points, topology, &[])?
                            .normals
                            .cpu()?
                            .iter()
                            .map(|v| unit(v.truncate().to_array()))
                            .collect()
                    };
                }
            }
        }
        if topology_same && out.positions == orig.positions && out.tri_flags == orig.tri_flags {
            out.normals.clone_from(&orig.normals);
            out.corner_normals = orig.corner_normals;
        }
        if topology_same && out.positions.len() == orig.positions.len() {
            out.attrs.clone_from(&orig.attrs);
            return Ok(out);
        }
        preserve_attributes(
            &mut out,
            orig,
            &source.original_vertex,
            topology_same,
            scene,
            snapshot,
        )?;
    }
    Ok(out)
}

fn affine_to_mat4(affine: &Affine) -> Mat4 {
    Mat4::from_cols(
        Vec4::new(affine[0], affine[4], affine[8], 0.0),
        Vec4::new(affine[1], affine[5], affine[9], 0.0),
        Vec4::new(affine[2], affine[6], affine[10], 0.0),
        Vec4::new(affine[3], affine[7], affine[11], 1.0),
    )
}

fn mat4_to_affine(matrix: &Mat4) -> Affine {
    [
        matrix.x_axis.x,
        matrix.y_axis.x,
        matrix.z_axis.x,
        matrix.w_axis.x,
        matrix.x_axis.y,
        matrix.y_axis.y,
        matrix.z_axis.y,
        matrix.w_axis.y,
        matrix.x_axis.z,
        matrix.y_axis.z,
        matrix.z_axis.z,
        matrix.w_axis.z,
    ]
}

enum Outcome {
    Mesh(GeoMesh),
    Instances(ba_geonodes_gpu::Instances),
}

fn evaluate_with(
    store: &crate::SceneStore,
    base: u64,
    entity: Id,
    engine: &Engine,
    evaluate: impl FnOnce(GeoMesh, &Source<'_>) -> Result<Outcome>,
) -> Result<ba_data_abi::scene_graph::CommitReceipt> {
    let snapshot = store
        .pin(base)
        .ok_or_else(|| anyhow!("base revision {base} is not pinned"))?;
    let mut scene = crate::scene::rebuild(&snapshot).context("rebuilding pinned scene")?;
    let overlay = scene
        .entities
        .get(&entity)
        .cloned()
        .ok_or_else(|| anyhow!("entity is not present in revision {base}"))?;
    ensure!(overlay.geometry != [0; 16], "entity has no geometry");
    let geometry_id = overlay.geometry;
    let original = scene
        .meshes
        .get(&geometry_id)
        .cloned()
        .ok_or_else(|| anyhow!("entity geometry is missing"))?;
    // The planner may need a host prefix for merge/bisect. It performs
    // the single upload at the first resident operation.
    let (base_mesh, original_vertex) = upper_mesh(&Engine::cpu(), &original)
        .with_context(|| format!("uploading geometry {geometry_id:?}"))?;
    let base_vertex_count = base_mesh.vertex_count();
    let base_triangles = triangle_list(&base_mesh.topology)?;
    let source = Source {
        mesh: &original,
        original_vertex,
        base_vertex_count,
        base_triangles,
    };
    let effective_slots = snapshot.bytes(overlay.override_slots).map_or_else(
        || original.slots.clone(),
        |raw| raw.as_chunks::<16>().0.to_vec(),
    );
    let outcome = evaluate(base_mesh, &source)?;
    match outcome {
        Outcome::Mesh(evaluated) => {
            let new_mesh = lower_evaluated(
                engine,
                &evaluated,
                Some(&source),
                original.slots.clone(),
                &mut scene,
                &snapshot,
                base,
                entity,
                &geometry_id,
            )?;
            if overlay.override_slots != NULL && new_mesh.slots.len() > effective_slots.len() {
                let mut extended = effective_slots;
                extended.extend_from_slice(&new_mesh.slots[extended.len()..]);
                scene.entities.get_mut(&entity).unwrap().override_slots =
                    scene.resources.raw(1, extended.into_flattened())?;
            }
            let shared = scene
                .entities
                .values()
                .any(|candidate| candidate.id != entity && candidate.geometry == geometry_id);
            if shared {
                let new_id = fresh_id(&scene, b"geometry", base, entity, &geometry_id)?;
                scene.meshes.insert(new_id, new_mesh);
                if let Some(target) = scene.entities.get_mut(&entity) {
                    target.geometry = new_id;
                }
            } else {
                scene.meshes.insert(geometry_id, new_mesh);
            }
        }
        Outcome::Instances(instances) => {
            let transforms = engine.download(&instances.transforms)?;
            // An instance socket represents the instances, not a union
            // with its point emitter. Retain the input for authoring only.
            let emitter = scene.entities.get_mut(&entity).unwrap();
            emitter.visibility = 0;
            emitter.flags &= !ba_data_abi::scene_graph::Entity::AUTHORED_HIDDEN;
            if transforms.is_empty() {
                return store.publish(base, "geonodes", scene.build()?);
            }
            let prototype = lower_evaluated(
                engine,
                &instances.prototype,
                None,
                effective_slots,
                &mut scene,
                &snapshot,
                base,
                entity,
                b"prototype",
            )?;
            let prototype_id = fresh_id(&scene, b"prototype", base, entity, &geometry_id)?;
            scene.meshes.insert(prototype_id, prototype);
            let parent_world = affine_to_mat4(&overlay.transform);
            for (index, transform) in transforms.iter().enumerate() {
                let mut tag = Vec::with_capacity(8);
                tag.extend_from_slice(&(index as u64).to_le_bytes());
                let id = fresh_id(&scene, b"instance", base, entity, &tag)?;
                let mut instance = Entity::new(id);
                // The worker requires flattened world-space instances.
                // The source ID is already part of the stable derived ID.
                instance.geometry = prototype_id;
                instance.visibility = overlay.visibility;
                instance.transform = mat4_to_affine(&(parent_world * *transform));
                scene.entities.insert(id, instance);
            }
        }
    }
    let next = scene.build().context("building evaluated scene")?;
    store.publish(base, "geonodes", next)
}

fn preserves_vertices(op: &Modifier) -> bool {
    match op {
        Modifier::Armature(_) | Modifier::Displace(_) => true,
        Modifier::Subsurf(s) => s.levels == 0,
        Modifier::Mirror(m) => !m.axes.iter().any(|&axis| axis),
        Modifier::Array(a) => a.count == 1 && a.merge.is_none(),
        _ => false,
    }
}

fn remap_skin(op: &mut Modifier, source: &Source<'_>) {
    if let Modifier::Armature(arm) = op
        && arm.weights.len() == source.mesh.positions.len()
    {
        arm.weights = source
            .original_vertex
            .iter()
            .map(|&i| arm.weights[i].clone())
            .collect();
    }
}

// Follow vertex-preserving input edges, including forward references.
// NodeGraph::compile has already validated every index and ruled out cycles.
fn base_domain(nodes: &[ba_geonodes_gpu::Node], mut id: usize, base: &GeoMesh) -> bool {
    use ba_geonodes_gpu::Node;
    loop {
        id = match &nodes[id] {
            Node::Input(m) => {
                return Arc::ptr_eq(&m.topology, &base.topology)
                    && m.vertex_count() == base.vertex_count();
            }
            Node::TransformGeometry { input, .. }
            | Node::SetPosition { input, .. }
            | Node::SetMaterial { input, .. }
            | Node::SetShadeSmooth { input, .. }
            | Node::SubdivideMesh { input, levels: 0 } => *input,
            Node::Modifier { input, modifier } if preserves_vertices(modifier) => *input,
            Node::MergeByDistance {
                input,
                distance: 0.,
            } => *input,
            _ => return false,
        };
    }
}

fn host_mesh(engine: &Engine, mesh: &GeoMesh) -> Result<GeoMesh> {
    let data = download(engine, mesh)?;
    let cpu = Engine::cpu();
    Ok(GeoMesh {
        positions: cpu.upload(&data.positions)?,
        normals: cpu.upload(&data.normals)?,
        uvs: cpu.upload(&data.uvs)?,
        materials: cpu.upload(&data.materials)?,
        smooth: cpu.upload(&data.smooth)?,
        topology: mesh.topology.clone(),
        indices: cpu.upload(&mesh.topology.indices)?,
        face_offsets: cpu.upload(&mesh.topology.face_offsets)?,
    })
}

/// Evaluate a GPU/CPU modifier stack on the mesh of the entity at base and
/// publish the resulting scene revision.
pub fn evaluate_stack(
    store: &crate::SceneStore,
    base: u64,
    entity: Id,
    engine: &Engine,
    stack: &[Modifier],
) -> Result<ba_data_abi::scene_graph::CommitReceipt> {
    evaluate_with(store, base, entity, engine, |mesh, source| {
        // UV or normal seams introduce additional resident vertices. Skin
        // weights supplied by callers are indexed by the pinned BSG1 vertices.
        let mut planned = std::borrow::Cow::Borrowed(stack);
        if source.original_vertex.len() != source.mesh.positions.len() {
            for (index, modifier) in stack.iter().enumerate() {
                if !preserves_vertices(modifier) {
                    break;
                }
                if matches!(modifier, Modifier::Armature(_)) {
                    remap_skin(&mut planned.to_mut()[index], source);
                }
            }
        }
        let evaluated = ba_geonodes_gpu::evaluate_stack(engine, &mesh, &planned)?;
        Ok(Outcome::Mesh(evaluated))
    })
}

/// Build and evaluate an arbitrary geometry-node graph from the mesh of the
/// entity at base and publish either the resulting mesh or generated instance
/// entities.
pub fn evaluate_graph(
    store: &crate::SceneStore,
    base: u64,
    entity: Id,
    engine: &Engine,
    build: impl FnOnce(GeoMesh) -> NodeGraph,
) -> Result<ba_data_abi::scene_graph::CommitReceipt> {
    try_evaluate_graph(store, base, entity, engine, |mesh| Ok(build(mesh)))
}

/// Fallible graph construction allows a device-resident density batch or
/// other geometry fields to feed the graph without an intermediate commit.
pub fn try_evaluate_graph(
    store: &crate::SceneStore,
    base: u64,
    entity: Id,
    engine: &Engine,
    build: impl FnOnce(GeoMesh) -> Result<NodeGraph>,
) -> Result<ba_data_abi::scene_graph::CommitReceipt> {
    use ba_geonodes_gpu::Node;
    evaluate_with(store, base, entity, engine, |mesh, source| {
        let mut graph = build(mesh.resident(engine)?)?;
        let host = graph.compile()?.host_nodes().collect::<Vec<_>>();
        for index in host {
            if let Node::Input(m) = &mut graph.nodes[index]
                && m.positions.buffer().is_some()
            {
                *m = host_mesh(engine, m)?;
            }
        }
        if source.original_vertex.len() != source.mesh.positions.len() {
            for index in 0..graph.nodes.len() {
                if let Node::Modifier {
                    input,
                    modifier: Modifier::Armature(_),
                } = &graph.nodes[index]
                    && base_domain(&graph.nodes, *input, &mesh)
                    && let Node::Modifier { modifier, .. } = &mut graph.nodes[index]
                {
                    remap_skin(modifier, source);
                }
            }
        }
        match graph.evaluate(engine)? {
            SocketValue::Mesh(mesh) => Ok(Outcome::Mesh(mesh)),
            SocketValue::Instances(instances) => Ok(Outcome::Instances(instances)),
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SceneStore;
    use ba_geonodes_gpu::{Direction, Displace, DistributePoints, MeshPrimitive, Node, Texture};
    use ba_data_abi::scene_graph::{Attribute, Entity, Scene};

    fn id(n: u32) -> Id {
        let mut id = [0; 16];
        id[..4].copy_from_slice(&n.to_le_bytes());
        id
    }

    fn square(material: Id) -> BsgMesh {
        BsgMesh {
            positions: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            indices: vec![[0, 1, 2], [0, 2, 3]],
            normals: vec![[0.0, 0.0, 1.0]; 4],
            corner_normals: false,
            uv: vec![
                [0.0, 0.0],
                [1.0, 0.0],
                [1.0, 1.0],
                [0.0, 0.0],
                [1.0, 1.0],
                [0.0, 1.0],
            ],
            tri_material: vec![0, 0],
            tri_flags: vec![1, 1],
            attrs: Vec::new(),
            slots: vec![material],
            author_topology: NULL,
            deform: NULL,
        }
    }

    fn store_with_mesh(mesh: BsgMesh) -> (SceneStore, Id, Id) {
        let material = id(1);
        let geometry = id(2);
        let entity = id(3);
        let mut scene = Scene::default();
        scene
            .materials
            .insert(material, MaterialGraph::principled([0.8, 0.5, 0.2]));
        scene.meshes.insert(geometry, mesh);
        let mut object = Entity::new(entity);
        object.geometry = geometry;
        scene.entities.insert(entity, object);
        (SceneStore::new(scene.build().unwrap()), entity, geometry)
    }

    #[test]
    fn lower_mesh_triangulates_and_expands_corner_uvs() {
        let engine = Engine::cpu();
        let topology = Topology {
            indices: vec![0, 1, 2, 3],
            face_offsets: vec![0, 4],
        };
        let positions = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ];
        let uvs = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(0.0, 1.0),
        ];
        let mesh = GeoMesh::new(&engine, &positions, topology, &uvs).unwrap();
        let material = id(7);
        let lowered = lower_mesh(&mesh, vec![material]).unwrap();
        assert_eq!(lowered.slots, vec![material]);
        assert_eq!(lowered.indices, vec![[0, 1, 2], [0, 2, 3]]);
        assert_eq!(lowered.tri_material, vec![0, 0]);
        assert_eq!(lowered.tri_flags, vec![1, 1]);
        assert_eq!(lowered.uv.len(), 6);
        assert_eq!(lowered.normals.len(), 4);
        assert!(!lowered.corner_normals);
        for (tri, indices) in lowered.indices.iter().enumerate() {
            for (j, &vertex) in indices.iter().enumerate() {
                assert_eq!(
                    lowered.uv[tri * 3 + j],
                    [uvs[vertex as usize].x, uvs[vertex as usize].y]
                );
            }
        }
    }

    #[test]
    fn adapter_roundtrips_vertex_domain_data_exactly() {
        let engine = Engine::cpu();
        let original = square(id(1));
        let (mesh, mapping) = upper_mesh(&engine, &original).unwrap();
        assert_eq!(mapping, vec![0, 1, 2, 3]);
        assert_eq!(mesh.vertex_count(), original.positions.len());
        let lowered = lower_mesh(&mesh, original.slots.clone()).unwrap();
        assert_eq!(lowered.positions, original.positions);
        assert_eq!(lowered.indices, original.indices);
        assert_eq!(lowered.normals, original.normals);
        assert_eq!(lowered.uv, original.uv);
        assert_eq!(lowered.tri_material, original.tri_material);
        assert_eq!(lowered.tri_flags, original.tri_flags);
    }

    #[test]
    fn adapter_splits_corner_normals_without_changing_corner_values() {
        let engine = Engine::cpu();
        let mut original = square(id(1));
        original.corner_normals = true;
        original.normals = vec![
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.2, 0.0, 1.0],
            [0.0, 0.0, 1.0],
        ];
        let (mesh, mapping) = upper_mesh(&engine, &original).unwrap();
        assert!(mesh.vertex_count() > original.positions.len());
        assert_eq!(mapping.len(), mesh.vertex_count());
        let lowered = lower_mesh(&mesh, original.slots.clone()).unwrap();
        assert_eq!(lowered.indices.len(), 2);
        for (tri, triangle) in lowered.indices.iter().enumerate() {
            for (j, &vertex) in triangle.iter().enumerate() {
                let corner = tri * 3 + j;
                assert!(
                    Vec3::from_array(lowered.normals[vertex as usize])
                        .abs_diff_eq(Vec3::from_array(original.normals[corner]).normalize(), 1e-6)
                );
                assert_eq!(lowered.uv[corner], original.uv[corner]);
            }
        }
    }

    #[test]
    fn uv_seam_survives_identity_and_skinning_graph() -> Result<()> {
        let mut input = square(id(1));
        input.uv[3] = [0.5, 0.5];
        for engine in [Some(Engine::cpu()), Engine::gpu().ok()]
            .into_iter()
            .flatten()
        {
            let (store, entity, geometry) = store_with_mesh(input.clone());
            let before = store.head();
            let identity = evaluate_stack(&store, 0, entity, &engine, &[])?;
            assert_eq!(identity.root, before.root());
            let armature = Modifier::Armature(ba_geonodes_gpu::Armature {
                bones: vec![Mat4::from_translation(Vec3::Z)],
                weights: vec![vec![(0, 1.)]; 4],
                dual_quaternion: true,
            });
            evaluate_graph(&store, 1, entity, &engine, |mesh| NodeGraph {
                nodes: vec![
                    Node::Input(mesh),
                    Node::Modifier {
                        input: 0,
                        modifier: Modifier::Subsurf(ba_geonodes_gpu::Subsurf {
                            levels: 0,
                            simple: true,
                        }),
                    },
                    Node::Modifier {
                        input: 1,
                        modifier: armature,
                    },
                ],
                output: 2,
            })?;
            let head = store.head();
            let mesh = head.mesh_view(geometry).unwrap();
            assert_eq!(mesh.positions.len(), 4);
            assert_eq!(mesh.record.flags, 0);
            assert_eq!(mesh.record.uv, before.mesh(geometry).unwrap().uv);
            assert!((mesh.position(0).unwrap()[2] - 1.).abs() < 1e-5);
            evaluate_graph(&store, 2, entity, &engine, |mesh| NodeGraph {
                nodes: vec![
                    Node::Input(mesh),
                    Node::Modifier {
                        input: 0,
                        modifier: Modifier::Mirror(ba_geonodes_gpu::Mirror {
                            axes: [true, false, false],
                            bisect: false,
                            merge: Some(0.0001),
                        }),
                    },
                ],
                output: 1,
            })?;
            assert_eq!(store.head().mesh(geometry).unwrap().triangles, 4);
        }
        Ok(())
    }
    #[test]
    fn modifier_stack_preserves_attributes_and_shared_geometry() {
        let material = id(1);
        let geometry = id(2);
        let first = id(3);
        let second = id(4);
        let mut scene = Scene::default();
        scene
            .materials
            .insert(material, MaterialGraph::principled([0.8, 0.5, 0.2]));
        let mut mesh = square(material);
        let vertex_name = scene.resources.string("weight").unwrap();
        let face_name = scene.resources.string("zone").unwrap();
        let vertex_data = scene
            .resources
            .raw(
                5,
                [1.0f32, 2.0, 3.0, 4.0]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            )
            .unwrap();
        let face_data = scene
            .resources
            .raw(
                3,
                [5u32, 6].into_iter().flat_map(u32::to_le_bytes).collect(),
            )
            .unwrap();
        let mut attrs = vec![
            Attribute {
                name: vertex_name,
                domain: 1,
                format: 5,
                semantic: 0,
                flags: 0,
                count: 4,
                data: vertex_data,
            },
            Attribute {
                name: face_name,
                domain: 5,
                format: 3,
                semantic: 0,
                flags: 0,
                count: 2,
                data: face_data,
            },
        ];
        attrs.sort_by_key(|attr| attr.name);
        mesh.attrs = attrs;
        scene.meshes.insert(geometry, mesh);
        for entity in [first, second] {
            let mut object = Entity::new(entity);
            object.geometry = geometry;
            scene.entities.insert(entity, object);
        }
        let store = SceneStore::new(scene.build().unwrap());
        let before = crate::scene::rebuild(&store.head().clone()).unwrap();
        let old_positions = before.meshes[&geometry].positions.clone();
        let old_attrs = before.meshes[&geometry].attrs.clone();
        let stack = [Modifier::Displace(Displace {
            texture: Texture::Noise {
                scale: 1.5,
                detail: 1,
                roughness: 0.5,
            },
            strength: 0.25,
            midlevel: 0.0,
            direction: Direction::Normal,
        })];
        let receipt = evaluate_stack(&store, 0, first, &Engine::cpu(), &stack).unwrap();
        assert_eq!(receipt.revision, 1);
        let snapshot = store.pin(1).unwrap();
        let after = crate::scene::rebuild(&snapshot).unwrap();
        let first_geometry = after.entities[&first].geometry;
        let second_geometry = after.entities[&second].geometry;
        assert_ne!(first_geometry, second_geometry);
        assert_eq!(second_geometry, geometry);
        assert_eq!(after.meshes[&geometry].positions, old_positions);
        assert_ne!(after.meshes[&first_geometry].positions, old_positions);
        assert_eq!(after.meshes[&first_geometry].attrs, old_attrs);
        assert_eq!(
            after.meshes[&first_geometry].uv,
            before.meshes[&geometry].uv
        );
    }

    #[test]
    fn graph_scatter_realization_updates_mesh_and_materials() {
        let material = id(1);
        let (store, entity, _) = store_with_mesh(square(material));
        let receipt = evaluate_graph(&store, 0, entity, &Engine::cpu(), |mesh| NodeGraph {
            nodes: vec![
                Node::Input(mesh),
                Node::DistributePointsOnFaces {
                    input: 0,
                    settings: DistributePoints {
                        count: 4,
                        seed: 7,
                        min_distance: 0.0,
                    },
                },
                Node::MeshPrimitive(MeshPrimitive::Cube {
                    size: Vec3::splat(0.1),
                }),
                Node::SetMaterial {
                    input: 2,
                    material: 1,
                },
                Node::InstanceOnPoints {
                    points: 1,
                    prototype: 3,
                    transform: Mat4::IDENTITY,
                },
                Node::RealizeInstances { input: 4 },
            ],
            output: 5,
        })
        .unwrap();
        assert_eq!(receipt.revision, 1);
        let snapshot = store.pin(1).unwrap();
        let scene = crate::scene::rebuild(&snapshot).unwrap();
        let geometry = scene.entities[&entity].geometry;
        let mesh = &scene.meshes[&geometry];
        assert_eq!(mesh.positions.len(), 32);
        assert_eq!(mesh.indices.len(), 48);
        assert!(mesh.tri_material.iter().all(|&index| index == 1));
        assert_eq!(mesh.slots.len(), 2);
        assert!(scene.materials.contains_key(&mesh.slots[1]));
    }

    #[test]
    fn graph_instances_generate_entities_sharing_prototype() {
        let material = id(1);
        let geometry = id(2);
        let entity = id(3);
        let mut scene = Scene::default();
        scene
            .materials
            .insert(material, MaterialGraph::principled([0.8, 0.5, 0.2]));
        scene.meshes.insert(geometry, square(material));
        let mut object = Entity::new(entity);
        object.geometry = geometry;
        object.transform[3] = 5.0;
        scene.entities.insert(entity, object);
        let store = SceneStore::new(scene.build().unwrap());
        let receipt = evaluate_graph(&store, 0, entity, &Engine::cpu(), |mesh| NodeGraph {
            nodes: vec![
                Node::Input(mesh),
                Node::MeshPrimitive(MeshPrimitive::Cube {
                    size: Vec3::splat(0.1),
                }),
                Node::InstanceOnPoints {
                    points: 0,
                    prototype: 1,
                    transform: Mat4::IDENTITY,
                },
            ],
            output: 2,
        })
        .unwrap();
        assert_eq!(receipt.revision, 1);
        let snapshot = store.pin(1).unwrap();
        let after = crate::scene::rebuild(&snapshot).unwrap();
        let generated: Vec<_> = after
            .entities
            .values()
            .filter(|candidate| candidate.id != entity)
            .collect();
        assert_eq!(generated.len(), 4);
        let prototype = generated[0].geometry;
        assert!(after.meshes.contains_key(&prototype));
        assert_eq!(after.meshes[&prototype].indices.len(), 12);
        let mut xs = Vec::new();
        let mut ids = std::collections::HashSet::new();
        for instance in &generated {
            assert!(ids.insert(instance.id));
            assert_eq!(instance.parent, [0; 16]);
            assert_eq!(instance.geometry, prototype);
            xs.push(instance.transform[3]);
        }
        xs.sort_by(f32::total_cmp);
        assert!((xs[0] - 5.0).abs() < 1e-5);
        assert!((xs[3] - 6.0).abs() < 1e-5);
    }
}

#[cfg(test)]
mod extra_tests {
    use super::*;
    use crate::SceneStore;
    use ba_geonodes_gpu::{Armature, Direction, Displace, Modifier, Texture};
    use ba_data_abi::scene_graph::{Attribute, Entity, Scene};

    fn id(n: u32) -> Id {
        let mut id = [0; 16];
        id[..4].copy_from_slice(&n.to_le_bytes());
        id
    }

    fn square(material: Id) -> BsgMesh {
        BsgMesh {
            positions: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            indices: vec![[0, 1, 2], [0, 2, 3]],
            normals: vec![[0.0, 0.0, 1.0]; 4],
            corner_normals: false,
            uv: vec![
                [0.0, 0.0],
                [1.0, 0.0],
                [1.0, 1.0],
                [0.0, 0.0],
                [1.0, 1.0],
                [0.0, 1.0],
            ],
            tri_material: vec![0, 0],
            tri_flags: vec![1, 1],
            attrs: Vec::new(),
            slots: vec![material],
            author_topology: NULL,
            deform: NULL,
        }
    }

    fn store_with(mesh: BsgMesh) -> (SceneStore, Id, Id) {
        let material = id(1);
        let geometry = id(2);
        let entity = id(3);
        let mut scene = Scene::default();
        scene
            .materials
            .insert(material, MaterialGraph::principled([0.8, 0.5, 0.2]));
        scene.meshes.insert(geometry, mesh);
        let mut object = Entity::new(entity);
        object.geometry = geometry;
        scene.entities.insert(entity, object);
        (SceneStore::new(scene.build().unwrap()), entity, geometry)
    }

    #[test]
    fn armature_stack_matches_cpu_and_gpu() {
        let material = id(1);
        let stack = [Modifier::Armature(Armature {
            bones: vec![Mat4::from_translation(Vec3::new(2.0, 0.0, 0.0))],
            weights: vec![vec![(0, 1.0)]; 4],
            dual_quaternion: false,
        })];
        let (cpu_store, entity, _) = store_with(square(material));
        let receipt = evaluate_stack(&cpu_store, 0, entity, &Engine::cpu(), &stack).unwrap();
        let cpu_scene = crate::scene::rebuild(&cpu_store.pin(1).unwrap()).unwrap();
        let cpu_geometry = cpu_scene.entities[&entity].geometry;
        let cpu_positions = cpu_scene.meshes[&cpu_geometry].positions.clone();
        assert_eq!(receipt.revision, 1);
        assert_eq!(cpu_positions[0], [2.0, 0.0, 0.0]);
        assert_eq!(cpu_positions[1], [3.0, 0.0, 0.0]);
        assert_eq!(cpu_positions[2], [3.0, 1.0, 0.0]);
        assert_eq!(cpu_positions[3], [2.0, 1.0, 0.0]);

        if let Ok(gpu) = Engine::gpu() {
            let (gpu_store, gpu_entity, _) = store_with(square(material));
            evaluate_stack(&gpu_store, 0, gpu_entity, &gpu, &stack).unwrap();
            let gpu_scene = crate::scene::rebuild(&gpu_store.pin(1).unwrap()).unwrap();
            let gpu_geometry = gpu_scene.entities[&gpu_entity].geometry;
            let gpu_positions = &gpu_scene.meshes[&gpu_geometry].positions;
            for (a, b) in cpu_positions.iter().zip(gpu_positions) {
                for (x, y) in a.iter().zip(b) {
                    assert!((x - y).abs() < 1e-4, "{a:?} vs {b:?}");
                }
            }
        }
    }

    #[test]
    fn displaced_split_corner_normals_remap_vertex_attributes() {
        let material = id(1);
        let geometry = id(2);
        let entity = id(3);
        let mut scene = Scene::default();
        scene
            .materials
            .insert(material, MaterialGraph::principled([0.8, 0.5, 0.2]));
        let mut mesh = square(material);
        mesh.corner_normals = true;
        mesh.normals = vec![
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.2, 0.0, 1.0],
            [0.0, 0.0, 1.0],
        ];
        let name = scene.resources.string("weight").unwrap();
        let data = scene
            .resources
            .raw(
                5,
                [1.0f32, 2.0, 3.0, 4.0]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            )
            .unwrap();
        mesh.attrs = vec![Attribute {
            name,
            domain: 1,
            format: 5,
            semantic: 0,
            flags: 0,
            count: 4,
            data,
        }];
        scene.meshes.insert(geometry, mesh);
        let mut object = Entity::new(entity);
        object.geometry = geometry;
        scene.entities.insert(entity, object);
        let store = SceneStore::new(scene.build().unwrap());
        let stack = [Modifier::Displace(Displace {
            texture: Texture::Noise {
                scale: 1.25,
                detail: 1,
                roughness: 0.5,
            },
            strength: 0.1,
            midlevel: 0.0,
            direction: Direction::Normal,
        })];
        evaluate_stack(&store, 0, entity, &Engine::cpu(), &stack).unwrap();
        let snapshot = store.pin(1).unwrap();
        let after = crate::scene::rebuild(&snapshot).unwrap();
        let out = &after.meshes[&after.entities[&entity].geometry];
        assert!(out.positions.len() > 4);
        assert_eq!(out.attrs.len(), 1);
        assert_eq!(out.attrs[0].count, out.positions.len() as u64);
        assert!(snapshot.bytes(out.attrs[0].data).is_some());
    }
}
