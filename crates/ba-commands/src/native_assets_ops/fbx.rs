//! FBX through the vendored writer and the `ufbx` reader. Geometry is written
//! in world space, Y up, in centimetres as FBX tools expect, and read back
//! into Z-up metres whatever the file's own axes and units are.
use super::model::{Material, Mesh, Model, Texture, z_up_to_y_up};
use glam::Mat4;
use std::collections::HashMap;
use std::path::Path;
use ufbx_write::{
    AttributeMapping, BLENDER_COMPAT_CREATOR, CoordinateAxes, CoordinateAxis, FBX_VERSION_7400,
    MaterialType, PropType, Scene, Vec2, Vec3,
};

fn phong(fbx: &mut Scene, material: &Material) -> Result<ufbx_write::Material, String> {
    let handle = fbx.create_material(MaterialType::FbxPhong, &material.name);
    let id = handle.0;
    let [r, g, b, a] = material.base_color.map(f64::from);
    let [er, eg, eb] = material.emissive.map(f64::from);
    let color = Vec3 { x: r, y: g, z: b };
    let white = Vec3 {
        x: 1.0,
        y: 1.0,
        z: 1.0,
    };
    fbx.set_vec3(id, "DiffuseColor", color)?;
    fbx.set_real(id, "DiffuseFactor", 1.0)?;
    fbx.set_vec3(
        id,
        "EmissiveColor",
        Vec3 {
            x: er,
            y: eg,
            z: eb,
        },
    )?;
    fbx.set_real(id, "EmissiveFactor", 1.0)?;
    fbx.set_vec3(id, "TransparentColor", white)?;
    fbx.set_real(id, "TransparencyFactor", 1.0 - a)?;
    fbx.add_real(id, "Opacity", PropType::Number, a)?;
    // Blender's Phong mapping: shininess from roughness, reflection from metallic.
    let shininess = ((1.0 - f64::from(material.roughness)) * 10.0).powi(2);
    fbx.add_real(id, "Shininess", PropType::Number, shininess)?;
    fbx.set_real(id, "ShininessExponent", shininess)?;
    fbx.set_vec3(id, "ReflectionColor", color)?;
    fbx.set_real(id, "ReflectionFactor", f64::from(material.metallic))?;
    Ok(handle)
}

/// Write every mesh as one node each to `path`; returns the file's bytes.
pub fn write(model: &Model, path: &Path) -> Result<u64, String> {
    let mut fbx = Scene::new(true)?;
    fbx.set_coordinate_axes(CoordinateAxes {
        right: CoordinateAxis::PositiveX,
        up: CoordinateAxis::PositiveY,
        front: CoordinateAxis::PositiveZ,
    });
    fbx.set_unit_scale_factor(1.0);
    fbx.set_save_info("", "Baku", "Baku", "5.3.0")?;
    // Each image is embedded once, under a file name its bytes can be saved as.
    let mut videos = Vec::with_capacity(model.textures.len());
    for texture in &model.textures {
        let extension = match image::guess_format(&texture.bytes) {
            Ok(format) => format.extensions_str().first().copied().unwrap_or("png"),
            Err(_) => "png",
        };
        let file = if texture
            .name
            .to_ascii_lowercase()
            .ends_with(&format!(".{extension}"))
        {
            texture.name.clone()
        } else {
            format!("{}.{extension}", texture.name)
        };
        let video = fbx.create_video(&texture.name);
        fbx.video_set_filename(video, &file);
        fbx.video_set_relative_filename(video, &file);
        fbx.video_set_content(video, &texture.bytes);
        videos.push((video, file));
    }
    let mut materials = Vec::with_capacity(model.materials.len());
    for material in &model.materials {
        let handle = phong(&mut fbx, material)?;
        for (property, image) in [
            ("DiffuseColor", material.texture),
            ("NormalMap", material.normal_texture),
            ("EmissiveColor", material.emissive_texture),
        ] {
            let Some((video, file)) = image.and_then(|index| videos.get(index)) else {
                continue;
            };
            let texture = fbx.create_texture(&format!("{}_{property}", material.name));
            fbx.texture_set_video(texture, *video);
            fbx.texture_set_filename(texture, file);
            fbx.texture_set_relative_filename(texture, file);
            fbx.material_set_texture(handle, property, texture);
        }
        materials.push(handle);
    }
    // Faces without a material share one neutral material where others have one.
    let mut neutral = None;
    let to_centimetres = Mat4::from_scale(glam::Vec3::splat(100.0)) * z_up_to_y_up();
    for source in &model.meshes {
        let mut mesh = source.clone();
        mesh.bake();
        mesh.apply(to_centimetres);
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
        // A node lists each material once, in the order faces first use it.
        if mesh.slots.iter().any(Option::is_some) {
            let mut on_node: HashMap<Option<usize>, i32> = HashMap::new();
            let mut per_face = Vec::with_capacity(mesh.face_count());
            for face in 0..mesh.face_count() {
                let material = mesh
                    .slots
                    .get(mesh.slot_of(face) as usize)
                    .copied()
                    .flatten();
                let next = on_node.len() as i32;
                let index = match on_node.get(&material) {
                    Some(&index) => index,
                    None => {
                        let handle = match material {
                            Some(material) => materials[material],
                            None => match neutral {
                                Some(handle) => handle,
                                None => {
                                    let handle =
                                        phong(&mut fbx, &Material::named("DefaultMaterial"))?;
                                    *neutral.insert(handle)
                                }
                            },
                        };
                        fbx.node_set_material(node, next as usize, handle);
                        on_node.insert(material, next);
                        next
                    }
                };
                per_face.push(index);
            }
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
        // Geometry is converted, so nodes carry only their own transforms.
        space_conversion: ufbx::SpaceConversion::ModifyGeometry,
        index_error_handling: ufbx::IndexErrorHandling::AbortLoading,
        use_blender_pbr_material: true,
        ignore_animation: true,
        ..Default::default()
    };
    let scene = ufbx::load_memory(bytes, options)
        .map_err(|e| format!("cannot read FBX: {}", e.description.as_ref() as &str))?;
    let mut model = Model::default();
    // An embedded image is imported once, whichever materials sample it.
    let mut embedded: Vec<(u32, usize)> = Vec::new();
    let mut external = 0usize;
    let mut image_of = |map: &ufbx::MaterialMap, model: &mut Model| -> Option<usize> {
        let texture = map.texture.as_ref()?;
        // A layered texture reads through to the file it holds.
        let texture = texture.file_textures.iter().next().unwrap_or(texture);
        let id = texture.element.element_id;
        if let Some((_, index)) = embedded.iter().find(|(known, _)| *known == id) {
            return Some(*index);
        }
        let bytes: &[u8] = texture.content.as_ref();
        let readable = matches!(
            image::guess_format(bytes),
            Ok(image::ImageFormat::Png | image::ImageFormat::Jpeg | image::ImageFormat::WebP)
        );
        if !readable {
            external += 1;
            return None;
        }
        let file: &str = texture.relative_filename.as_ref();
        let name = file.rsplit(['/', '\\']).next().unwrap_or(file);
        let name = if name.is_empty() {
            texture.element.name.as_ref()
        } else {
            name
        };
        model.textures.push(Texture {
            name: name.to_owned(),
            bytes: bytes.to_vec(),
        });
        embedded.push((id, model.textures.len() - 1));
        Some(model.textures.len() - 1)
    };
    for source in scene.materials.iter() {
        let mut material = Material::named(source.element.name.as_ref() as &str);
        let pbr = &source.pbr;
        if pbr.base_color.has_value {
            let factor = if pbr.base_factor.has_value {
                pbr.base_factor.value_vec4.x
            } else {
                1.0
            };
            let c = &pbr.base_color.value_vec4;
            material.base_color = [c.x * factor, c.y * factor, c.z * factor, 1.0].map(|v| v as f32);
        }
        if pbr.opacity.has_value {
            material.base_color[3] = pbr.opacity.value_vec4.x as f32;
        } else if pbr.transmission_factor.has_value {
            material.base_color[3] = (1.0 - pbr.transmission_factor.value_vec4.x) as f32;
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
        material.texture = image_of(&pbr.base_color, &mut model);
        material.normal_texture = image_of(&pbr.normal_map, &mut model);
        material.emissive_texture = image_of(&pbr.emission_color, &mut model);
        if material.emissive_texture.is_some() && material.emissive == [0.; 3] {
            material.emissive = [1.; 3];
        }
        model.materials.push(material);
    }
    if external > 0 {
        model.warnings.push(format!(
            "{external} FBX texture(s) not imported: the file names them without embedding a PNG, JPEG or WebP image"
        ));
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
    model.sanitize()?;
    model.meshes.retain(|mesh| mesh.face_count() > 0);
    if model.meshes.is_empty() {
        return Err("the FBX file has no polygon meshes".into());
    }
    Ok(model)
}
