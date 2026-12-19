use std::sync::Arc;

use anyhow::{Result, bail};

use crate::{Engine, Mat4, Mesh, Topology, Vec4};

const MAX_TOPOLOGY_INDICES: usize = 32_000_000;

const TRANSFORM_WGSL: &str = r#"
struct BaGeoXfParams {
    xform: mat4x4<f32>, normal_xform: mat4x4<f32>,
};

@group(0) @binding(0) var<storage, read> ba_geo_xf_src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> ba_geo_xf_dst: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> ba_geo_xf_params: BaGeoXfParams;

@group(0) @binding(3) var<storage, read> src_normal: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> dst_normal: array<vec4f>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= arrayLength(&ba_geo_xf_src)) {
        return;
    }
    let n=ba_geo_xf_params.normal_xform*src_normal[idx];
    dst_normal[idx]=select(vec4f(0),normalize(n),dot(n,n)>0.);
    let p = ba_geo_xf_src[idx];
    let q = ba_geo_xf_params.xform * vec4<f32>(p.xyz, 1.0);
    ba_geo_xf_dst[idx] = vec4<f32>(q.xyz, 1.0);
}
"#;

fn reverse_topology(topology: &Topology) -> Topology {
    let mut indices = Vec::with_capacity(topology.indices.len());
    for face in topology.faces() {
        indices.extend(face.iter().rev().copied());
    }
    Topology {
        indices,
        face_offsets: topology.face_offsets.clone(),
    }
}

// Inverting an affine matrix can round the homogeneous row by a few ulps.
pub(crate) fn affine(mut m: Mat4) -> Result<Mat4> {
    if !m.is_finite() || !m.row(3).abs_diff_eq(Vec4::W, 1e-5) {
        bail!("expected finite affine matrix");
    }
    m.x_axis.w = 0.;
    m.y_axis.w = 0.;
    m.z_axis.w = 0.;
    m.w_axis.w = 1.;
    Ok(m)
}

pub fn transform(e: &Engine, m: &Mesh, transform: Mat4) -> Result<Mesh> {
    m.validate()?;
    let transform = affine(transform)?;
    let mut result = m.clone();
    if transform.determinant() < 0. {
        result.topology = Arc::new(reverse_topology(&m.topology));
        result.indices = e.upload(&result.topology.indices)?;
    }
    let normal_matrix = super::instances::normal_matrix_for(&transform);
    let n = m.vertex_count();
    if e.is_gpu() {
        result.positions = e.alloc(n)?;
        result.normals = e.alloc(n)?;
        let params = e.upload(&[transform, normal_matrix])?;
        e.dispatch(
            "geo_transform",
            TRANSFORM_WGSL,
            n,
            &[
                &m.positions,
                &result.positions,
                &params,
                &m.normals,
                &result.normals,
            ],
        )?;
    } else {
        let positions: Vec<_> = m.positions.cpu()?.iter().map(|&p| transform * p).collect();
        let normals: Vec<_> = m
            .normals
            .cpu()?
            .iter()
            .map(|&n| (normal_matrix * n).normalize_or_zero())
            .collect();
        result.positions = e.upload(&positions)?;
        result.normals = e.upload(&normals)?;
    }
    Ok(result)
}
pub fn join(e: &Engine, meshes: &[Mesh]) -> Result<Mesh> {
    let mut total_vertices = 0usize;
    let mut total_faces = 0usize;
    let mut total_indices = 0usize;

    for m in meshes {
        let vc = m.positions.len();
        if m.normals.len() != vc || m.uvs.len() != vc {
            bail!("join: vertex buffer lengths do not match");
        }
        let fc = m.topology.face_count();
        if m.materials.len() != fc || m.smooth.len() != fc {
            bail!("join: face attribute lengths do not match face count");
        }
        total_vertices = total_vertices
            .checked_add(vc)
            .ok_or_else(|| anyhow::anyhow!("join: vertex count overflow"))?;
        total_faces = total_faces
            .checked_add(fc)
            .ok_or_else(|| anyhow::anyhow!("join: face count overflow"))?;
        total_indices = total_indices
            .checked_add(m.topology.indices.len())
            .ok_or_else(|| anyhow::anyhow!("join: index count overflow"))?;
    }

    crate::check_size(total_vertices)?;
    crate::check_size(total_faces)?;
    if total_indices > MAX_TOPOLOGY_INDICES {
        bail!("join: topology index count exceeds limit");
    }

    if total_vertices == 0 {
        if total_faces != 0 || total_indices != 0 {
            bail!("join: faces reference no vertices");
        }
        return Mesh::new(e, &[], Topology::default(), &[]);
    }

    let mut indices = Vec::with_capacity(total_indices);
    let mut face_offsets = Vec::with_capacity(total_faces + 1);
    face_offsets.push(0);
    let mut vertex_base = 0usize;
    let mut index_base = 0usize;
    for m in meshes {
        let vc = m.positions.len();
        for &idx in &m.topology.indices {
            let local = idx as usize;
            if local >= vc {
                bail!("join: topology index out of range");
            }
            let shifted = vertex_base
                .checked_add(local)
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| anyhow::anyhow!("join: vertex index overflow"))?;
            indices.push(shifted);
        }
        for &off in m.topology.face_offsets.iter().skip(1) {
            let shifted = index_base
                .checked_add(off as usize)
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| anyhow::anyhow!("join: face offset overflow"))?;
            face_offsets.push(shifted);
        }
        vertex_base += vc;
        index_base += m.topology.indices.len();
    }
    let topology = Topology {
        indices,
        face_offsets,
    };

    Ok(Mesh {
        positions: e.concatenate(meshes.iter().map(|m| &m.positions))?,
        normals: e.concatenate(meshes.iter().map(|m| &m.normals))?,
        uvs: e.concatenate(meshes.iter().map(|m| &m.uvs))?,
        materials: e.concatenate(meshes.iter().map(|m| &m.materials))?,
        smooth: e.concatenate(meshes.iter().map(|m| &m.smooth))?,
        indices: e.upload(&topology.indices)?,
        face_offsets: e.upload(&topology.face_offsets)?,
        topology: Arc::new(topology),
    })
}

#[cfg(test)]
mod tests {
    use super::{join, transform};
    use crate::{Engine, Mat4, Mesh, Topology, Vec2, Vec3, Vec4};

    fn triangle_mesh(e: &Engine) -> anyhow::Result<Mesh> {
        let topology = Topology {
            indices: vec![0, 1, 2],
            face_offsets: vec![0, 3],
        };
        Mesh::new(
            e,
            &[Vec3::ZERO, Vec3::X, Vec3::Y],
            topology,
            &[Vec2::ZERO, Vec2::X, Vec2::Y],
        )
    }

    #[test]
    fn transform_negative_determinant_reverses_winding() -> anyhow::Result<()> {
        let e = Engine::cpu();
        let m = triangle_mesh(&e)?;
        let mirrored = transform(&e, &m, Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0)))?;
        assert_eq!(mirrored.vertex_count(), 3);
        assert_eq!(mirrored.topology.indices, vec![2, 1, 0]);
        assert_eq!(mirrored.topology.face_offsets, vec![0, 3]);
        let pos = mirrored.positions.cpu()?;
        assert!((pos[1].x + 1.0).abs() < 1e-6);
        assert_eq!(mirrored.uvs.cpu()?, m.uvs.cpu()?);
        assert_eq!(mirrored.materials.cpu()?, m.materials.cpu()?);
        assert_eq!(mirrored.smooth.cpu()?, m.smooth.cpu()?);
        Ok(())
    }

    #[test]
    fn transform_rejects_non_finite_matrix() -> anyhow::Result<()> {
        let e = Engine::cpu();
        let m = triangle_mesh(&e)?;
        let mut mat = Mat4::IDENTITY;
        mat.w_axis.x = f32::NAN;
        assert!(transform(&e, &m, mat).is_err());
        Ok(())
    }

    #[test]
    fn join_offsets_indices_and_preserves_attributes() -> anyhow::Result<()> {
        let e = Engine::cpu();
        let topology = Topology {
            indices: vec![0, 1, 2],
            face_offsets: vec![0, 3],
        };
        let uvs = [Vec2::ZERO, Vec2::X, Vec2::Y];
        let first = Mesh::from_parts(
            &e,
            e.upload(&[
                Vec4::new(0.0, 0.0, 0.0, 1.0),
                Vec4::new(1.0, 0.0, 0.0, 1.0),
                Vec4::new(0.0, 1.0, 0.0, 1.0),
            ])?,
            e.upload(&uvs)?,
            topology.clone(),
            e.upload(&[4])?,
            e.upload(&[1])?,
        )?;
        let second = Mesh::from_parts(
            &e,
            e.upload(&[
                Vec4::new(2.0, 0.0, 0.0, 1.0),
                Vec4::new(3.0, 0.0, 0.0, 1.0),
                Vec4::new(2.0, 1.0, 0.0, 1.0),
            ])?,
            e.upload(&uvs)?,
            topology,
            e.upload(&[9])?,
            e.upload(&[0])?,
        )?;
        let joined = join(&e, &[first, second])?;
        assert_eq!(joined.vertex_count(), 6);
        assert_eq!(joined.topology.indices, vec![0, 1, 2, 3, 4, 5]);
        assert_eq!(joined.topology.face_offsets, vec![0, 3, 6]);
        assert_eq!(joined.materials.cpu()?, &[4, 9]);
        assert_eq!(joined.smooth.cpu()?, &[1, 0]);
        assert_eq!(joined.uvs.len(), 6);
        assert_eq!(joined.normals.len(), 6);
        Ok(())
    }

    #[test]
    fn join_empty_is_empty() -> anyhow::Result<()> {
        let e = Engine::cpu();
        let joined = join(&e, &[])?;
        assert_eq!(joined.vertex_count(), 0);
        assert_eq!(joined.topology.face_count(), 0);
        Ok(())
    }
}
