use std::sync::Arc;

use bytemuck::{Pod, Zeroable};

use crate::{
    Buf, Engine, Mat3, Mat4, Mesh, Result, Topology, Vec2, Vec3, Vec4, anyhow, check_size, ensure,
};

const MAX_REALIZED_INDICES: usize = 32_000_000;

const INSTANCE_TRANSFORMS_WGSL: &str = r#"
struct InstanceTransformParams {
    transform: mat4x4<f32>,
};

@group(0) @binding(0) var<storage, read> point_positions: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> instance_params: InstanceTransformParams;
@group(0) @binding(2) var<storage, read_write> instance_transforms: array<mat4x4<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) invocation_id: vec3<u32>) {
    let index = invocation_id.x;
    if (index >= arrayLength(&instance_transforms)) {
        return;
    }
    let point = point_positions[index];
    let placement = mat4x4<f32>(
        vec4<f32>(1.0, 0.0, 0.0, 0.0),
        vec4<f32>(0.0, 1.0, 0.0, 0.0),
        vec4<f32>(0.0, 0.0, 1.0, 0.0),
        vec4<f32>(point.xyz, 1.0),
    );
    instance_transforms[index] = placement * instance_params.transform;
}
"#;

const REALIZE_GEOMETRY_WGSL: &str = r#"
struct RealizeGeometryParams {
    normal_matrix: mat4x4<f32>,
    proto_vertices: u32,
    proto_faces: u32,
    pad0: u32,
    pad1: u32,
};

@group(0) @binding(0) var<storage, read> proto_positions: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> proto_normals: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> proto_uvs: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> instance_transforms: array<mat4x4<f32>>;
@group(0) @binding(4) var<storage, read> geometry_params: RealizeGeometryParams;
@group(0) @binding(5) var<storage, read_write> realized_positions: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> realized_normals: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> realized_uvs: array<vec2<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) invocation_id: vec3<u32>) {
    let index = invocation_id.x;
    if (index >= arrayLength(&realized_positions)) {
        return;
    }
    let proto_count = max(geometry_params.proto_vertices, 1u);
    let instance_index = index / proto_count;
    let local_index = index % proto_count;
    let transform = instance_transforms[instance_index];
    let source_position = proto_positions[local_index];
    let world_position = transform * vec4<f32>(source_position.xyz, 1.0);
    realized_positions[index] = vec4<f32>(world_position.xyz, 1.0);

    let source_normal = proto_normals[local_index];
    let world_normal = geometry_params.normal_matrix * vec4<f32>(source_normal.xyz, 0.0);
    let normal_length = length(world_normal.xyz);
    var unit_normal = vec3<f32>(0.0, 0.0, 0.0);
    if (normal_length > 1e-12) {
        unit_normal = world_normal.xyz / normal_length;
    }
    realized_normals[index] = vec4<f32>(unit_normal, 0.0);
    realized_uvs[index] = proto_uvs[local_index];
}
"#;

const REALIZE_ATTRIBUTES_WGSL: &str = r#"
struct RealizeAttributeParams {
    normal_matrix: mat4x4<f32>,
    proto_vertices: u32,
    proto_faces: u32,
    pad0: u32,
    pad1: u32,
};

@group(0) @binding(0) var<storage, read> proto_materials: array<u32>;
@group(0) @binding(1) var<storage, read> proto_smooth: array<u32>;
@group(0) @binding(2) var<storage, read_write> realized_materials: array<u32>;
@group(0) @binding(3) var<storage, read_write> realized_smooth: array<u32>;
@group(0) @binding(4) var<storage, read> attribute_params: RealizeAttributeParams;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) invocation_id: vec3<u32>) {
    let index = invocation_id.x;
    if (index >= arrayLength(&realized_materials)) {
        return;
    }
    let face_count = max(attribute_params.proto_faces, 1u);
    let local_face = index % face_count;
    if (local_face >= arrayLength(&proto_materials) || local_face >= arrayLength(&proto_smooth)) {
        return;
    }
    realized_materials[index] = proto_materials[local_face];
    realized_smooth[index] = proto_smooth[local_face];
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RealizeParams {
    normal_matrix: Mat4,
    proto_vertices: u32,
    proto_faces: u32,
    pad0: u32,
    pad1: u32,
}

/// A compact batch of rigid/affine instance transforms referencing a shared prototype.
#[derive(Clone)]
pub struct Instances {
    pub transforms: Buf<Mat4>,
    pub prototype: Mesh,
    normal_matrix: Mat4,
}

pub(super) fn normal_matrix_for(transform: &Mat4) -> Mat4 {
    let linear = Mat3::from_mat4(*transform);
    let determinant = linear.determinant();
    if determinant.is_finite() && determinant.abs() > 1e-12 {
        Mat4::from_mat3(linear.inverse().transpose())
    } else {
        Mat4::from_mat3(linear)
    }
}

fn validate_transform(transform: &Mat4) -> Result<()> {
    ensure!(
        transform.is_finite() && transform.row(3) == Vec4::W,
        "expected finite affine instance transform"
    );
    Ok(())
}

/// Instance the prototype at every vertex of `points`, using `transform` as the
/// prototype's local transform. The per-instance matrix is `T(point) * transform`.
pub fn instance_on_points(
    e: &Engine,
    points: &Mesh,
    prototype: &Mesh,
    transform: Mat4,
) -> Result<Instances> {
    validate_transform(&transform)?;
    let count = points.vertex_count();
    check_size(count)?;
    let normal_matrix = normal_matrix_for(&transform);
    ensure!(
        prototype.normals.len() == prototype.vertex_count(),
        "prototype normals length does not match vertex count"
    );
    ensure!(
        prototype.uvs.len() == prototype.vertex_count(),
        "prototype uvs length does not match vertex count"
    );

    let transforms = if e.is_gpu() {
        let out = e.alloc::<Mat4>(count)?;
        let params = e.upload::<Mat4>(&[transform])?;
        e.dispatch(
            "geonodes-instance-transforms",
            INSTANCE_TRANSFORMS_WGSL,
            count,
            &[&points.positions, &params, &out],
        )?;
        out
    } else {
        let source_points = points.positions.cpu()?;
        let mut data = Vec::with_capacity(count);
        for point in source_points {
            let placement = Mat4::from_translation(Vec3::new(point.x, point.y, point.z));
            data.push(placement * transform);
        }
        e.upload(&data)?
    };

    Ok(Instances {
        transforms,
        prototype: prototype.clone(),
        normal_matrix,
    })
}

fn plan_realized_topology(prototype: &Mesh, count: usize, flip: bool) -> Result<Topology> {
    let topo = &prototype.topology;
    let total = topo
        .indices
        .len()
        .checked_mul(count)
        .ok_or_else(|| anyhow!("realization size overflow"))?;
    ensure!(total <= MAX_REALIZED_INDICES, "too many instance corners");
    let mut indices = Vec::with_capacity(total);
    let mut face_offsets = Vec::with_capacity(topo.face_count() * count + 1);
    face_offsets.push(0);
    let mut local = topo.indices.clone();
    if flip {
        for span in topo.face_offsets.windows(2) {
            local[span[0] as usize..span[1] as usize].reverse();
        }
    }
    for i in 0..count {
        let offset = indices.len() as u32;
        let base = (i * prototype.vertex_count()) as u32;
        indices.extend(local.iter().map(|v| v + base));
        face_offsets.extend(topo.face_offsets[1..].iter().map(|v| v + offset));
    }
    Ok(Topology {
        indices,
        face_offsets,
    })
}

/// Materialize all instances into one mesh. Geometry and face attributes are
/// gathered in batched GPU kernels on a GPU backend, never read back.
pub fn realize(e: &Engine, instances: &Instances) -> Result<Mesh> {
    if e.is_gpu() && instances.transforms.buffer().is_none() {
        let uploaded = Instances {
            transforms: e.upload(instances.transforms.cpu()?)?,
            prototype: instances.prototype.resident(e)?,
            normal_matrix: instances.normal_matrix,
        };
        return realize(e, &uploaded);
    }
    let prototype = &instances.prototype;
    let count = instances.transforms.len();
    let proto_v = prototype.vertex_count();
    check_size(count)?;

    if count == 0 || proto_v == 0 {
        return Mesh::new(e, &[], Topology::default(), &[]);
    }

    let total_vertices = proto_v
        .checked_mul(count)
        .ok_or_else(|| anyhow!("instance realization vertex count overflow"))?;
    check_size(total_vertices)?;

    ensure!(
        prototype.positions.len() == proto_v
            && prototype.normals.len() == proto_v
            && prototype.uvs.len() == proto_v,
        "prototype vertex attributes are not full length"
    );

    let proto_faces = prototype.topology.face_count();
    let total_faces = proto_faces
        .checked_mul(count)
        .ok_or_else(|| anyhow!("instance realization face count overflow"))?;
    ensure!(
        total_faces <= MAX_REALIZED_INDICES,
        "instance realization exceeds {MAX_REALIZED_INDICES} faces"
    );
    ensure!(
        prototype.materials.len() == proto_faces && prototype.smooth.len() == proto_faces,
        "prototype face attributes are not full length"
    );

    prototype.validate()?;
    let Topology {
        indices,
        face_offsets,
    } = plan_realized_topology(prototype, count, instances.normal_matrix.determinant() < 0.)?;
    let positions;
    let normals;
    let uvs;
    let materials;
    let smooth;

    if e.is_gpu() {
        let out_positions = e.alloc::<Vec4>(total_vertices)?;
        let out_normals = e.alloc::<Vec4>(total_vertices)?;
        let out_uvs = e.alloc::<Vec2>(total_vertices)?;
        let params = e.upload::<RealizeParams>(&[RealizeParams {
            normal_matrix: instances.normal_matrix,
            proto_vertices: proto_v as u32,
            proto_faces: proto_faces as u32,
            pad0: 0,
            pad1: 0,
        }])?;
        e.dispatch(
            "geonodes-realize-geometry",
            REALIZE_GEOMETRY_WGSL,
            total_vertices,
            &[
                &prototype.positions,
                &prototype.normals,
                &prototype.uvs,
                &instances.transforms,
                &params,
                &out_positions,
                &out_normals,
                &out_uvs,
            ],
        )?;
        let out_materials = e.alloc::<u32>(total_faces)?;
        let out_smooth = e.alloc::<u32>(total_faces)?;
        if total_faces > 0 {
            e.dispatch(
                "geonodes-realize-attributes",
                REALIZE_ATTRIBUTES_WGSL,
                total_faces,
                &[
                    &prototype.materials,
                    &prototype.smooth,
                    &out_materials,
                    &out_smooth,
                    &params,
                ],
            )?;
        }
        positions = out_positions;
        normals = out_normals;
        uvs = out_uvs;
        materials = out_materials;
        smooth = out_smooth;
    } else {
        let transforms = instances.transforms.cpu()?;
        ensure!(
            transforms.len() == count,
            "instance transform count mismatch"
        );
        let source_positions = prototype.positions.cpu()?;
        let source_normals = prototype.normals.cpu()?;
        let source_uvs = prototype.uvs.cpu()?;
        ensure!(
            source_positions.len() == proto_v
                && source_normals.len() == proto_v
                && source_uvs.len() == proto_v,
            "prototype vertex attribute buffers are not full length"
        );

        let linear_normal = Mat3::from_mat4(instances.normal_matrix);
        let mut out_positions = Vec::with_capacity(total_vertices);
        let mut out_normals = Vec::with_capacity(total_vertices);
        let mut out_uvs = Vec::with_capacity(total_vertices);
        for transform in transforms {
            for local in 0..proto_v {
                let source_position = source_positions[local];
                let world_position = *transform
                    * Vec4::new(source_position.x, source_position.y, source_position.z, 1.0);
                out_positions.push(Vec4::new(
                    world_position.x,
                    world_position.y,
                    world_position.z,
                    1.0,
                ));
                let source_normal = source_normals[local];
                let normal =
                    linear_normal * Vec3::new(source_normal.x, source_normal.y, source_normal.z);
                let normal = if normal.length_squared() > 1e-24 {
                    normal.normalize()
                } else {
                    Vec3::ZERO
                };
                out_normals.push(Vec4::new(normal.x, normal.y, normal.z, 0.0));
                out_uvs.push(source_uvs[local]);
            }
        }

        let (out_materials, out_smooth) = if total_faces > 0 {
            let source_materials = prototype.materials.cpu()?;
            let source_smooth = prototype.smooth.cpu()?;
            ensure!(
                source_materials.len() == proto_faces && source_smooth.len() == proto_faces,
                "prototype face attribute buffers are not full length"
            );
            let mut filled_materials = Vec::with_capacity(total_faces);
            let mut filled_smooth = Vec::with_capacity(total_faces);
            for _ in 0..count {
                filled_materials.extend_from_slice(source_materials);
                filled_smooth.extend_from_slice(source_smooth);
            }
            (filled_materials, filled_smooth)
        } else {
            (Vec::new(), Vec::new())
        };

        positions = e.upload(&out_positions)?;
        normals = e.upload(&out_normals)?;
        uvs = e.upload(&out_uvs)?;
        materials = e.upload(&out_materials)?;
        smooth = e.upload(&out_smooth)?;
    }

    let index_buf = e.upload(&indices)?;
    let offset_buf = e.upload(&face_offsets)?;
    Ok(Mesh {
        positions,
        normals,
        uvs,
        topology: Arc::new(Topology {
            indices,
            face_offsets,
        }),
        indices: index_buf,
        face_offsets: offset_buf,
        materials,
        smooth,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn triangle_prototype(e: &Engine) -> Result<Mesh> {
        let mut topology = Topology::default();
        topology.push(&[0, 1, 2]);
        Mesh::new(
            e,
            &[
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
            ],
            topology,
            &[
                Vec2::new(0.0, 0.0),
                Vec2::new(1.0, 0.0),
                Vec2::new(0.0, 1.0),
            ],
        )
    }

    fn point_mesh(e: &Engine, points: &[Vec3]) -> Result<Mesh> {
        Mesh::new(e, points, Topology::default(), &[])
    }

    #[test]
    fn realizes_transformed_instances_with_uvs_and_faces() -> Result<()> {
        let e = Engine::cpu();
        let prototype = triangle_prototype(&e)?;
        let points = point_mesh(&e, &[Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 2.0, 0.0)])?;
        let transform = Mat4::from_translation(Vec3::new(0.0, 0.0, 5.0))
            * Mat4::from_scale(Vec3::new(2.0, 2.0, 2.0));
        let instances = instance_on_points(&e, &points, &prototype, transform)?;
        let realized = realize(&e, &instances)?;

        assert_eq!(realized.vertex_count(), 6);
        assert_eq!(realized.topology.face_count(), 2);
        assert_eq!(realized.uvs.len(), 6);
        assert_eq!(realized.normals.len(), 6);
        assert_eq!(realized.materials.len(), 2);
        assert_eq!(realized.smooth.len(), 2);
        assert_eq!(realized.topology.indices.len(), 6);
        assert_eq!(realized.topology.face_offsets, vec![0, 3, 6]);

        let positions = realized.positions.cpu()?;
        assert!((positions[0].truncate() - Vec3::new(1.0, 0.0, 5.0)).length() < 1e-5);
        assert!((positions[2].truncate() - Vec3::new(1.0, 2.0, 5.0)).length() < 1e-5);
        assert!((positions[3].truncate() - Vec3::new(0.0, 2.0, 5.0)).length() < 1e-5);
        assert!(positions.iter().all(|position| position.w == 1.0));

        let uvs = realized.uvs.cpu()?;
        assert_eq!(uvs[0], Vec2::new(0.0, 0.0));
        assert_eq!(&uvs[3..], &uvs[..3]);
        assert_eq!(realized.topology.indices, vec![0, 1, 2, 3, 4, 5]);
        Ok(())
    }

    #[test]
    fn empty_points_and_empty_prototypes_realize_empty() -> Result<()> {
        let e = Engine::cpu();
        let prototype = triangle_prototype(&e)?;
        let no_points = point_mesh(&e, &[])?;
        let instances = instance_on_points(&e, &no_points, &prototype, Mat4::IDENTITY)?;
        let realized = realize(&e, &instances)?;
        assert_eq!(realized.vertex_count(), 0);
        assert_eq!(realized.topology.face_count(), 0);
        assert_eq!(realized.topology.face_offsets, vec![0]);

        let points = point_mesh(&e, &[Vec3::ZERO])?;
        let empty_proto = point_mesh(&e, &[])?;
        let instances = instance_on_points(&e, &points, &empty_proto, Mat4::IDENTITY)?;
        let realized = realize(&e, &instances)?;
        assert_eq!(realized.vertex_count(), 0);
        assert_eq!(realized.topology.face_count(), 0);
        Ok(())
    }

    #[test]
    fn rejects_non_finite_transform() -> Result<()> {
        let e = Engine::cpu();
        let prototype = triangle_prototype(&e)?;
        let points = point_mesh(&e, &[Vec3::ZERO])?;
        let mut transform = Mat4::IDENTITY;
        transform.x_axis.x = f32::NAN;
        assert!(instance_on_points(&e, &points, &prototype, transform).is_err());
        Ok(())
    }
}
