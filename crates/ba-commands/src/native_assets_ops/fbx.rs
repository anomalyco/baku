//! FBX through the vendored writer and the `ufbx` reader. Geometry is written
//! in world space, Y up, one unit a metre, and read back into Z-up metres.
use super::model::{Material, Mesh, Model, z_up_to_y_up};
use std::path::Path;
use ufbx_write::{
    AttributeMapping, BLENDER_COMPAT_CREATOR, CoordinateAxes, CoordinateAxis, FBX_VERSION_7400,
    MaterialType, Scene, Vec2, Vec3,
};

/// Write every mesh as one node each to `path`; returns the file's bytes.
pub fn write(model: &Model, path: &Path) -> Result<u64, String> {
    let mut fbx = Scene::new(true)?;
    fbx.set_coordinate_axes(CoordinateAxes {
        right: CoordinateAxis::PositiveX,
        up: CoordinateAxis::PositiveY,
        front: CoordinateAxis::PositiveZ,
    });
    // FBX units are centimetres; 100 makes one unit a metre.
    fbx.set_unit_scale_factor(100.0);
    let settings = fbx.global_settings_id();
    let _ = fbx.set_real(settings, "OriginalUnitScaleFactor", 100.0);
    let _ = fbx.set_save_info("", "Baku", "Baku", "5.3.0");
    let mut materials = Vec::with_capacity(model.materials.len());
    for material in &model.materials {
        let handle = fbx.create_material(MaterialType::FbxPhong, &material.name);
        let [r, g, b, a] = material.base_color.map(f64::from);
        let [er, eg, eb] = material.emissive.map(f64::from);
        fbx.set_vec3(handle.0, "DiffuseColor", Vec3 { x: r, y: g, z: b })?;
        fbx.set_real(handle.0, "DiffuseFactor", 1.0)?;
        fbx.set_real(handle.0, "TransparencyFactor", 1.0 - a)?;
        fbx.set_vec3(
            handle.0,
            "EmissiveColor",
            Vec3 {
                x: er,
                y: eg,
                z: eb,
            },
        )?;
        fbx.set_real(handle.0, "EmissiveFactor", 1.0)?;
        // Blender's Phong mapping: shininess from roughness, reflection from metallic.
        let shininess = ((1.0 - f64::from(material.roughness)) * 10.0).powi(2);
        fbx.set_real(handle.0, "Shininess", shininess)?;
        fbx.set_real(handle.0, "ShininessExponent", shininess)?;
        fbx.set_real(handle.0, "ReflectionFactor", f64::from(material.metallic))?;
        materials.push(handle);
    }
    for source in &model.meshes {
        let mut mesh = source.clone();
        mesh.bake();
        mesh.apply(z_up_to_y_up());
        if mesh.face_count() == 0 {
            continue;
        }
        let node = fbx.create_node(&mesh.name);
        let data = fbx.create_mesh(&mesh.name);
        let vec3 = |p: &[f32; 3]| Vec3 {
            x: f64::from(p[0]),
            y: f64::from(p[1]),
            z: f64::from(p[2]),
        };
        let vertices: Vec<Vec3> = mesh.positions.iter().map(vec3).collect();
        fbx.mesh_set_vertices(data, &vertices);
        let indices: Vec<i32> = mesh.corners.iter().map(|&v| v as i32).collect();
        let offsets: Vec<i32> = mesh.face_offsets.iter().map(|&o| o as i32).collect();
        fbx.mesh_set_polygons(data, &indices, &offsets)?;
        if !mesh.normals.is_empty() {
            let normals: Vec<Vec3> = mesh.normals.iter().map(vec3).collect();
            fbx.mesh_set_normals(data, &normals, AttributeMapping::PolygonVertex);
        }
        if !mesh.uvs.is_empty() {
            let uvs: Vec<Vec2> = mesh
                .uvs
                .iter()
                .map(|uv| Vec2 {
                    x: f64::from(uv[0]),
                    y: f64::from(uv[1]),
                })
                .collect();
            fbx.mesh_set_uvs(data, 0, "UVMap", &uvs, AttributeMapping::PolygonVertex);
        }
        // Node materials are dense: only the slots that name a material.
        let mut dense = Vec::with_capacity(mesh.slots.len());
        let mut count = 0;
        for slot in &mesh.slots {
            dense.push(slot.map(|material| {
                fbx.node_set_material(node, count, materials[material]);
                count += 1;
                count as i32 - 1
            }));
        }
        if count > 0 {
            let per_face: Vec<i32> = (0..mesh.face_count())
                .map(|face| {
                    dense
                        .get(mesh.slot_of(face) as usize)
                        .copied()
                        .flatten()
                        .unwrap_or(0)
                })
                .collect();
            fbx.mesh_set_face_material(data, &per_face);
        }
        fbx.mesh_add_instance(data, node);
    }
    fbx.prepare(false);
    let errors = fbx.take_errors();
    if let Some(error) = fbx.fatal_error().or_else(|| errors.into_iter().next()) {
        return Err(error);
    }
    fbx.save_file(path, FBX_VERSION_7400, false, Some(BLENDER_COMPAT_CREATOR))
}

/// Read every mesh instance of a binary or ASCII FBX file.
pub fn read(bytes: &[u8]) -> Result<Model, String> {
    let options = ufbx::LoadOpts {
        target_axes: ufbx::CoordinateAxes::right_handed_z_up(),
        target_unit_meters: 1.0,
        use_blender_pbr_material: true,
        ignore_animation: true,
        ..Default::default()
    };
    let scene = ufbx::load_memory(bytes, options)
        .map_err(|e| format!("cannot read FBX: {}", e.description.as_ref() as &str))?;
    let mut model = Model::default();
    for source in scene.materials.iter() {
        let mut material = Material::named(source.element.name.as_ref() as &str);
        let pbr = &source.pbr;
        if pbr.base_color.has_value {
            let c = &pbr.base_color.value_vec4;
            material.base_color = [c.x as f32, c.y as f32, c.z as f32, 1.0];
        }
        if pbr.opacity.has_value {
            material.base_color[3] = pbr.opacity.value_vec4.x as f32;
        }
        if pbr.roughness.has_value {
            material.roughness = pbr.roughness.value_vec4.x as f32;
        }
        if pbr.metalness.has_value {
            material.metallic = pbr.metalness.value_vec4.x as f32;
        }
        if pbr.emission_color.has_value {
            let factor = if pbr.emission_factor.has_value {
                pbr.emission_factor.value_vec4.x
            } else {
                1.0
            };
            let c = &pbr.emission_color.value_vec4;
            material.emissive = [c.x, c.y, c.z].map(|v| (v * factor) as f32);
        }
        model.materials.push(material);
    }
    let material_index = |material: &ufbx::Material| {
        scene
            .materials
            .iter()
            .position(|other| other.element.element_id == material.element.element_id)
    };
    for node in scene.nodes.iter() {
        let Some(source) = node.mesh.as_ref() else {
            continue;
        };
        let name: &str = node.element.name.as_ref();
        let mut mesh = Mesh::named(if name.is_empty() { "Mesh" } else { name });
        let m = &node.geometry_to_world;
        mesh.transform = [
            m.m00, m.m01, m.m02, m.m03, m.m10, m.m11, m.m12, m.m13, m.m20, m.m21, m.m22, m.m23,
        ]
        .map(|v| v as f32);
        mesh.positions = source
            .vertices
            .iter()
            .map(|p| [p.x as f32, p.y as f32, p.z as f32])
            .collect();
        let normals = source.vertex_normal.exists && !source.generated_normals;
        let uvs = source.vertex_uv.exists;
        for (index, face) in source.faces.iter().enumerate() {
            let range = face.index_begin as usize..(face.index_begin + face.num_indices) as usize;
            if range.len() < 3 {
                continue;
            }
            let ring: Vec<u32> = range.clone().map(|i| source.vertex_indices[i]).collect();
            mesh.push_face(&ring);
            for i in range {
                if normals {
                    let n = &source.vertex_normal[i];
                    mesh.normals.push([n.x as f32, n.y as f32, n.z as f32]);
                }
                if uvs {
                    let uv = &source.vertex_uv[i];
                    mesh.uvs.push([uv.x as f32, uv.y as f32]);
                }
            }
            mesh.face_slots
                .push(source.face_material.get(index).copied().unwrap_or(0));
        }
        let materials = if node.materials.is_empty() {
            &source.materials
        } else {
            &node.materials
        };
        mesh.slots = materials.iter().map(|m| material_index(m)).collect();
        if mesh.slots.is_empty() {
            mesh.face_slots.clear();
        } else {
            let last = mesh.slots.len() as u32 - 1;
            for slot in &mut mesh.face_slots {
                *slot = (*slot).min(last);
            }
        }
        if mesh.face_count() > 0 {
            model.meshes.push(mesh);
        }
    }
    if model.meshes.is_empty() {
        return Err("the FBX file has no polygon meshes".into());
    }
    model.sanitize()?;
    Ok(model)
}
