//! Coordinates, normals, vectors and context input nodes.

use super::surface::Definition;
use ba_data_abi::blend::{Blend, Value as BlendValue, dna::Field, material::Node};
use ba_data_abi::scene_graph::shader::Value;
use glam::{Mat4, Vec4};
use std::collections::HashMap;

fn from_blend_matrix(m: [[f32; 4]; 4]) -> Mat4 {
    Mat4::from_cols(
        Vec4::new(m[0][0], m[0][1], m[0][2], 0.0),
        Vec4::new(m[1][0], m[1][1], m[1][2], 0.0),
        Vec4::new(m[2][0], m[2][1], m[2][2], 0.0),
        Vec4::new(m[3][0], m[3][1], m[3][2], 1.0),
    )
}

fn target_object_matrix(
    file: &Blend<'_>,
    n: &Node,
    worlds: Option<&HashMap<u64, Mat4>>,
) -> Option<Mat4> {
    if n.custom1 != 0 {
        return None;
    }
    let name = n
        .tex_coord()
        .and_then(|c| c.object_name.as_deref())
        .filter(|name| !name.is_empty());
    let id = if n.id != 0 {
        n.id
    } else {
        n.tex_coord().and_then(|c| c.object).unwrap_or(0)
    };
    if id == 0 && name.is_none() {
        return None;
    }
    if id != 0 {
        if let Some(matrix) = worlds.and_then(|worlds| worlds.get(&id)) {
            return Some(*matrix);
        }
        if let Some(matrix) = file.object_world(id) {
            return Some(from_blend_matrix(matrix));
        }
    }
    if let Some(name) = name {
        for object in file.objects() {
            if object.name != name {
                continue;
            }
            if let Some(matrix) = worlds.and_then(|worlds| worlds.get(&object.old)) {
                return Some(*matrix);
            }
            if let Some(matrix) = file.object_world(object.old) {
                return Some(from_blend_matrix(matrix));
            }
        }
    }
    None
}

fn active_scene<'a>(file: &'a Blend<'a>) -> Option<BlendValue<'a>> {
    file.ids("GLOB")
        .next()
        .and_then(|glob| glob.follow("curscene"))
        .filter(|scene| scene.ty() == "Scene")
        .or_else(|| file.ids("SC").next())
}

fn active_view_layer<'a>(file: &'a Blend<'a>, scene: BlendValue<'a>) -> Option<BlendValue<'a>> {
    let active = file
        .ids("GLOB")
        .next()
        .map_or(0, |glob| glob.ptr("cur_view_layer"));
    scene
        .list("view_layers")
        .find(|layer| active != 0 && layer.old() == active)
        .or_else(|| scene.list("view_layers").next())
}

fn property_member<'a>(id: BlendValue<'a>, name: &str) -> Option<BlendValue<'a>> {
    [
        "id.properties",
        "id_properties",
        "id.system_properties",
        "system_properties",
    ]
    .into_iter()
    .filter_map(|path| id.follow(path))
    .find_map(|root| {
        if root.ty() != "IDProperty" || root.int("type") != 6 {
            return None;
        }
        root.list("data.group")
            .find(|property| property.ty() == "IDProperty" && property.string("name") == name)
    })
}

fn idprop_rgba(item: BlendValue<'_>) -> Option<[f32; 4]> {
    let endian = item.header().endian;
    match item.int("type") {
        1 | 10 => {
            let value = item.int("data.val") as f32;
            Some([value, value, value, 1.0])
        }
        2 => {
            let value = item.float("data.val");
            Some([value, value, value, 1.0])
        }
        8 => {
            let low = item.field("data.val")?.bytes();
            let high = item.field("data.val2")?.bytes();
            let bytes: [u8; 8] = [low, high].concat().try_into().ok()?;
            let value = f64::from_bits(endian.u64(bytes)) as f32;
            Some([value, value, value, 1.0])
        }
        5 => {
            let subtype = item.int("subtype");
            let len = item.int("len");
            if !(1..=4).contains(&len) {
                return None;
            }
            let len = usize::try_from(len).ok()?;
            let bytes = item.data("data.pointer")?;
            let mut out = [0.0, 0.0, 0.0, 1.0];
            match subtype {
                1 => {
                    let slice = bytes.get(..len * 4)?;
                    for (index, chunk) in slice.as_chunks::<4>().0.iter().enumerate() {
                        out[index] = endian.u32(*chunk) as i32 as f32;
                    }
                }
                2 => {
                    let slice = bytes.get(..len * 4)?;
                    for (index, chunk) in slice.as_chunks::<4>().0.iter().enumerate() {
                        out[index] = endian.f32(*chunk);
                    }
                }
                8 => {
                    let slice = bytes.get(..len * 8)?;
                    for (index, chunk) in slice.as_chunks::<8>().0.iter().enumerate() {
                        out[index] = f64::from_bits(endian.u64(*chunk)) as f32;
                    }
                }
                _ => return None,
            }
            Some(out)
        }
        _ => None,
    }
}

fn resolve_path<'a>(
    file: &'a Blend<'a>,
    value: BlendValue<'a>,
    path: &str,
) -> Option<(BlendValue<'a>, &'a Field)> {
    let dna = file.dna();
    let mut current = value;
    let segments: Vec<&str> = path.split('.').collect();
    if segments.is_empty() || segments.iter().any(|segment| segment.is_empty()) {
        return None;
    }
    for (index, segment) in segments.iter().enumerate() {
        let sdna = dna.find(current.ty())?;
        let field = dna.field(sdna, segment)?;
        if index + 1 == segments.len() {
            if field.pointer {
                return None;
            }
            return Some((current.field(segment)?, field));
        }
        current = if field.pointer {
            current.follow(segment)?
        } else {
            current.field(segment)?
        };
    }
    None
}

fn find_field<'a>(
    file: &'a Blend<'a>,
    id: BlendValue<'a>,
    path: &str,
) -> Option<(BlendValue<'a>, &'a Field)> {
    if let Some(found) = resolve_path(file, id, path) {
        return Some(found);
    }
    if id.ty() != "ID" && !path.starts_with("id.") {
        return resolve_path(file, id, &format!("id.{path}"));
    }
    None
}

fn scalar_f32(value: BlendValue<'_>, ty_name: &str, endian: ba_data_abi::blend::Endian) -> Option<f32> {
    match ty_name {
        "float" => {
            let bytes: [u8; 4] = value.bytes().try_into().ok()?;
            Some(endian.f32(bytes))
        }
        "double" => {
            let bytes: [u8; 8] = value.bytes().try_into().ok()?;
            Some(f64::from_bits(endian.u64(bytes)) as f32)
        }
        "bool" | "char" | "uchar" | "int" | "short" | "ushort" | "uint" | "int8_t" | "uint8_t"
        | "int16_t" | "uint16_t" | "int32_t" | "uint32_t" | "int64_t" | "uint64_t" => {
            Some(value.int("") as f32)
        }
        _ => None,
    }
}

fn is_integer_array_ty(ty_name: &str) -> bool {
    matches!(
        ty_name,
        "int" | "short" | "ushort" | "uint" | "int8_t" | "uint8_t" | "int16_t" | "uint16_t"
            | "int32_t" | "uint32_t" | "int64_t" | "uint64_t"
    )
}

fn field_rgba<'a>(
    file: &'a Blend<'a>,
    value: BlendValue<'a>,
    field: &'a Field,
) -> Option<[f32; 4]> {
    let dna = file.dna();
    let full_name = dna.field_name(field);
    let array = full_name.contains('[');
    let ty_name = dna.type_name(field.ty);
    let endian = value.header().endian;
    if array {
        if !(1..=4).contains(&field.count) {
            return None;
        }
        let mut out = [0.0, 0.0, 0.0, 1.0];
        if ty_name == "float" {
            let slice = value.bytes().get(..field.count * 4)?;
            for (index, chunk) in slice.as_chunks::<4>().0.iter().enumerate() {
                out[index] = endian.f32(*chunk);
            }
            return Some(out);
        }
        if ty_name == "double" {
            let slice = value.bytes().get(..field.count * 8)?;
            for (index, chunk) in slice.as_chunks::<8>().0.iter().enumerate() {
                out[index] = f64::from_bits(endian.u64(*chunk)) as f32;
            }
            return Some(out);
        }
        if is_integer_array_ty(ty_name) {
            for (index, slot) in out.iter_mut().enumerate().take(field.count) {
                let item = value.at(index)?;
                *slot = item.int("") as f32;
            }
            return Some(out);
        }
        return None;
    }
    let value = scalar_f32(value, ty_name, endian)?;
    Some([value, value, value, 1.0])
}

fn rna_sdna_paths(ty: &str, name: &str) -> Option<&'static [&'static str]> {
    Some(match (ty, name) {
        ("Scene", "frame_current") => &["r.cfra"],
        ("Scene", "frame_start") => &["r.sfra"],
        ("Scene", "frame_end") => &["r.efra"],
        ("Scene", "frame_step") => &["r.frame_step"],
        ("Scene", "frame_subframe") => &["r.subframe"],
        ("Scene", "render.resolution_x") => &["r.xsch"],
        ("Scene", "render.resolution_y") => &["r.ysch"],
        ("Scene", "render.resolution_percentage") => &["r.size"],
        ("Scene", "render.fps") => &["r.frs_sec"],
        ("Scene", "render.fps_base") => &["r.frs_sec_base"],
        ("Scene", "render.pixel_aspect_x") => &["r.xasp"],
        ("Scene", "render.pixel_aspect_y") => &["r.yasp"],
        ("Scene", "render.border_min_x") => &["r.border.xmin"],
        ("Scene", "render.border_max_x") => &["r.border.xmax"],
        ("Scene", "render.border_min_y") => &["r.border.ymin"],
        ("Scene", "render.border_max_y") => &["r.border.ymax"],
        ("Scene", "render.frame_map_old") => &["r.framapto"],
        ("Scene", "render.frame_map_new") => &["r.images"],
        ("Scene", "render.image_settings.quality") => &["r.im_format.quality"],
        ("Scene", "render.image_settings.compression") => &["r.im_format.compress"],
        ("Scene", "render.dither_intensity") => &["r.dither_intensity"],
        ("Scene", "eevee.taa_render_samples") => &["eevee.taa_render_samples"],
        ("Scene", "view_settings.exposure") => &["view_settings.exposure"],
        ("Scene", "view_settings.gamma") => &["view_settings.gamma"],
        ("Scene", "unit_settings.scale_length") => &["unit.scale_length"],
        ("World", "color") => &["horr", "horg", "horb"],
        _ => return None,
    })
}

fn sdna_field_rgba<'a>(
    file: &'a Blend<'a>,
    id: BlendValue<'a>,
    name: &str,
) -> Option<[f32; 4]> {
    if let Some(paths) = rna_sdna_paths(id.ty(), name) {
        if paths.len() == 1 {
            return find_field(file, id, paths[0])
                .and_then(|(value, field)| field_rgba(file, value, field));
        }
        let mut out = [0.0, 0.0, 0.0, 1.0];
        for (slot, path) in out.iter_mut().zip(paths.iter()) {
            let (value, field) = find_field(file, id, path)?;
            let dna = file.dna();
            let full_name = dna.field_name(field);
            if field.pointer || full_name.contains('[') {
                return None;
            }
            *slot = scalar_f32(value, dna.type_name(field.ty), value.header().endian)?;
        }
        return Some(out);
    }
    let (value, field) = find_field(file, id, name)?;
    field_rgba(file, value, field)
}

fn find_rgba_property<'a>(
    file: &'a Blend<'a>,
    id: BlendValue<'a>,
    name: &str,
) -> Option<[f32; 4]> {
    if let Some(property) = property_member(id, name) {
        return idprop_rgba(property);
    }
    sdna_field_rgba(file, id, name)
}

fn view_layer_rgba(file: &Blend<'_>, name: &str) -> [f32; 4] {
    let Some(scene) = active_scene(file) else {
        return [0.0; 4];
    };
    if let Some(layer) = active_view_layer(file, scene)
        && let Some(rgba) = find_rgba_property(file, layer, name)
    {
        return rgba;
    }
    if let Some(rgba) = find_rgba_property(file, scene, name) {
        return rgba;
    }
    if let Some(world) = scene.follow("world").filter(|world| world.ty() == "World")
        && let Some(rgba) = find_rgba_property(file, world, name)
    {
        return rgba;
    }
    [0.0; 4]
}

fn attribute_definition(name: String, missing: [f32; 3], missing_alpha: f32) -> Definition {
    Definition::new("attribute")
        .param("attribute", Value::Str(name))
        .param("missing", Value::F3(missing))
        .param("missing_alpha", Value::F32(missing_alpha))
        .out("Color", "color")
        .out("Alpha", "alpha")
        .out("Vector", "vector")
        .out("Fac", "fac")
}

pub(super) fn describe(
    file: &Blend<'_>,
    n: &Node,
    worlds: Option<&HashMap<u64, Mat4>>,
) -> Option<Definition> {
    match n.idname.as_str() {
        "ShaderNodeAttribute" => {
            let storage = file.get(n.old)?.follow("storage")?;
            let name = storage.string("name");
            if name.is_empty() {
                return None;
            }
            match storage.int("type") {
                0 => Some(
                    Definition::new("attribute")
                        .param("attribute", Value::Str(name.to_owned()))
                        .out("Color", "color")
                        .out("Alpha", "alpha")
                        .out("Vector", "vector")
                        .out("Fac", "fac"),
                ),
                1 => Some(attribute_definition(
                    format!(".cycles.obj.{name}"),
                    [0.0; 3],
                    0.0,
                )),
                2 => Some(attribute_definition(
                    format!(".cycles.inst.{name}"),
                    [0.0; 3],
                    0.0,
                )),
                3 => {
                    let [r, g, b, a] = view_layer_rgba(file, name);
                    Some(attribute_definition(
                        format!(".cycles.view_layer.{name}"),
                        [r, g, b],
                        a,
                    ))
                }
                _ => None,
            }
        }
        "ShaderNodeAmbientOcclusion" => Some(
            Definition::new("ambient_occlusion")
                .input("Color", "color")
                .input("Distance", "distance")
                .input("Normal", "normal")
                .param(
                    "samples",
                    Value::I32(if n.custom1 == 0 { 16 } else { i32::from(n.custom1).clamp(1, 128) }),
                )
                .param("inside", Value::Bool(n.custom2 & 1 != 0))
                .param("only_local", Value::Bool(n.custom2 & 2 != 0))
                .out("Color", "color")
                .out("AO", "ao"),
        ),
        "ShaderNodeBevel" => Some(
            Definition::new("bevel")
                .input("Radius", "radius")
                .input("Normal", "normal")
                .param(
                    "samples",
                    Value::I32(if n.custom1 == 0 { 4 } else { i32::from(n.custom1).clamp(1, 128) }),
                )
                .out("Normal", "bevel"),
        ),
        "ShaderNodeMapping" => {
            let mapping_type = n
                .mapping()
                .map_or(i32::from(n.custom1), |mapping| mapping.mapping_type);
            let mapping_type = match mapping_type {
                0 => "point",
                1 => "texture",
                2 => "vector",
                3 => "normal",
                _ => return None,
            };
            Some(
                Definition::new("mapping")
                    .input("Vector", "vector")
                    .input("Location", "location")
                    .input("Rotation", "rotation")
                    .input("Scale", "scale")
                    .param("mapping_type", Value::Enum(mapping_type.to_owned()))
                    .out("Vector", "vector"),
            )
        }
        "ShaderNodeTexCoord" => {
            let from_dupli = n.custom1 != 0;
            let mut def = Definition::new("texture_coordinate")
                .param("from_dupli", Value::Bool(from_dupli))
                .out("Generated", "generated")
                .out("Normal", "normal")
                .out("UV", "UV")
                .out("Object", "object")
                .out("Camera", "camera")
                .out("Window", "window")
                .out("Reflection", "reflection");
            if let Some(matrix) = target_object_matrix(file, n, worlds) {
                def = def
                    .param("use_transform", Value::Bool(true))
                    .param("ob_tfm_x", Value::F3(matrix.x_axis.truncate().to_array()))
                    .param("ob_tfm_y", Value::F3(matrix.y_axis.truncate().to_array()))
                    .param("ob_tfm_z", Value::F3(matrix.z_axis.truncate().to_array()))
                    .param("ob_tfm_t", Value::F3(matrix.w_axis.truncate().to_array()));
            }
            Some(def)
        }
        "ShaderNodeUVMap" => Some(
            // Only the active UV layer is represented by texture_coordinate.UV.
            Definition::new("texture_coordinate")
                .param("from_dupli", Value::Bool(n.custom1 != 0))
                .out("UV", "UV"),
        ),
        "ShaderNodeNormalMap" => {
            let storage = file.get(n.old).and_then(|value| value.follow("storage"));
            let field = |name: &str, default: i64| match storage {
                Some(value) => value.field(name).map_or(default, |field| field.int("")),
                None => default,
            };
            let space = match field("space", 0) {
                0 => "tangent",
                1 => "object",
                2 => "world",
                3 => "blender_object",
                4 => "blender_world",
                _ => return None,
            };
            let convention = match field("convention", 0) {
                0 => "opengl",
                1 => "directx",
                _ => return None,
            };
            let base = match field("base", 1) {
                0 => "original",
                1 => "displaced",
                _ => return None,
            };
            let uv_map = storage.map_or("", |value| value.string("uv_map"));
            let mut def = Definition::new("normal_map")
                .input("Strength", "strength")
                .input("Color", "color")
                .param("space", Value::Enum(space.to_owned()))
                .param("convention", Value::Enum(convention.to_owned()))
                .param("base", Value::Enum(base.to_owned()))
                .out("Normal", "normal");
            if !uv_map.is_empty() {
                def = def.param("attribute", Value::Str(format!(".cycles.uv.{uv_map}")));
            }
            Some(def)
        }
        "ShaderNodeBump" => {
            let invert = n.bump().map(|bump| bump.invert).unwrap_or(n.custom1 != 0);
            let property_flag = |root: BlendValue<'_>| -> bool {
                root.ty() == "IDProperty"
                    && root.int("type") == 6
                    && root
                        .list("data.group")
                        .find(|prop| {
                            prop.ty() == "IDProperty"
                                && prop.string("name") == "use_object_space"
                        })
                        .is_some_and(|prop| match prop.int("type") {
                            1 | 10 => prop.int("data.val") != 0,
                            2 => prop.float("data.val") != 0.0,
                            _ => false,
                        })
            };
            let use_object_space = file.get(n.old).is_some_and(|value| {
                if (value.int("custom1") & 2 != 0) || value.int("custom2") != 0 {
                    return true;
                }
                if value
                    .follow("storage")
                    .and_then(|storage| storage.field("use_object_space"))
                    .is_some_and(|field| field.int("") != 0)
                {
                    return true;
                }
                if value
                    .field("use_object_space")
                    .is_some_and(|field| field.int("") != 0)
                {
                    return true;
                }
                let mut roots = Vec::new();
                for path in ["id.properties", "id.system_properties"] {
                    if let Some(root) = value.follow(path) {
                        roots.push(root);
                    }
                }
                if let Some(id) = value.follow("id") {
                    for path in ["properties", "system_properties"] {
                        if let Some(root) = id.follow(path) {
                            roots.push(root);
                        }
                    }
                }
                roots.into_iter().any(property_flag)
            });
            Some(
                Definition::new("bump")
                    .input("Strength", "strength")
                    .input("Distance", "distance")
                    .input("Filter Width", "filter_width")
                    .input("Height", "height")
                    .input("Normal", "normal")
                    .param("invert", Value::Bool(invert))
                    .param("use_object_space", Value::Bool(use_object_space))
                    .out("Normal", "normal"),
            )
        }
        "ShaderNodeFresnel" => Some(
            Definition::new("fresnel")
                .input("IOR", "IOR")
                .input("Normal", "normal")
                .out("Fac", "fac"),
        ),
        "ShaderNodeLayerWeight" => Some(
            Definition::new("layer_weight")
                .input("Blend", "blend")
                .input("Normal", "normal")
                .out("Fresnel", "fresnel")
                .out("Facing", "facing"),
        ),
        "ShaderNodeNewGeometry" => Some(
            Definition::new("geometry")
                .out("Position", "position")
                .out("Normal", "normal")
                .out("Tangent", "tangent")
                .out("True Normal", "true_normal")
                .out("Incoming", "incoming")
                .out("Parametric", "parametric")
                .out("Backfacing", "backfacing"),
        ),
        "ShaderNodeLightPath" => Some(
            Definition::new("light_path")
                .out("Is Camera Ray", "is_camera_ray")
                .out("Is Shadow Ray", "is_shadow_ray")
                .out("Is Diffuse Ray", "is_diffuse_ray")
                .out("Is Glossy Ray", "is_glossy_ray")
                .out("Is Singular Ray", "is_singular_ray")
                .out("Is Reflection Ray", "is_reflection_ray")
                .out("Is Transmission Ray", "is_transmission_ray")
                .out("Is Volume Scatter Ray", "is_volume_scatter_ray")
                .out("Ray Length", "ray_length")
                .out("Ray Depth", "ray_depth")
                .out("Diffuse Depth", "diffuse_depth")
                .out("Glossy Depth", "glossy_depth")
                .out("Transparent Depth", "transparent_depth")
                .out("Transmission Depth", "transmission_depth")
                .out("Portal Depth", "portal_depth"),
        ),
        "ShaderNodeCameraData" => Some(
            Definition::new("camera_info")
                .out("View Vector", "view_vector")
                .out("View Z Depth", "view_z_depth")
                .out("View Distance", "view_distance"),
        ),
        "ShaderNodeHairInfo" => Some(
            Definition::new("hair_info")
                .out("Is Strand", "is_strand")
                .out("Intercept", "intercept")
                .out("Length", "size")
                .out("Thickness", "thickness")
                .out("Tangent Normal", "tangent_normal")
                .out("Random", "index"),
        ),
        "ShaderNodeObjectInfo" => Some(
            Definition::new("object_info")
                .out("Location", "location")
                .out("Color", "color")
                .out("Alpha", "alpha")
                .out("Object Index", "object_index")
                .out("Material Index", "material_index")
                .out("Random", "random"),
        ),
        "ShaderNodeParticleInfo" => Some(
            Definition::new("particle_info")
                .out("Age", "age")
                .out("Angular Velocity", "angular_velocity")
                .out("Index", "index")
                .out("Lifetime", "lifetime")
                .out("Location", "location")
                .out("Random", "random")
                .out("Size", "size")
                .out("Velocity", "velocity"),
        ),
        "ShaderNodeVectorTransform" => {
            let storage = file.get(n.old).and_then(|v| v.follow("storage"));
            let transform_type = match storage.map_or(0, |s| s.int("type")) {
                0 => "vector",
                1 => "point",
                2 => "normal",
                _ => return None,
            };
            let space = |code: i64| match code {
                0 => Some("world"),
                1 => Some("object"),
                2 => Some("camera"),
                _ => None,
            };
            let convert_from = space(storage.map_or(0, |s| s.int("convert_from")))?;
            let convert_to = space(storage.map_or(1, |s| s.int("convert_to")))?;
            Some(
                Definition::new("vector_transform")
                    .input("Vector", "vector")
                    .param("transform_type", Value::Enum(transform_type.to_owned()))
                    .param("convert_from", Value::Enum(convert_from.to_owned()))
                    .param("convert_to", Value::Enum(convert_to.to_owned()))
                    .out("Vector", "vector"),
            )
        }
        "ShaderNodeDisplacement" => {
            let space = if n.custom1 == 1 { "object" } else { "world" };
            Some(
                Definition::new("displacement")
                    .input("Height", "height")
                    .input("Midlevel", "midlevel")
                    .input("Scale", "scale")
                    .input("Normal", "normal")
                    .param("space", Value::Enum(space.into()))
                    .out("Displacement", "displacement"),
            )
        }
        "ShaderNodeVectorDisplacement" => {
            let space = match n.custom1 {
                0 => "tangent",
                1 => "object",
                2 => "world",
                _ => return None,
            };
            Some(
                Definition::new("vector_displacement")
                    .input("Vector", "vector")
                    .input("Midlevel", "midlevel")
                    .input("Scale", "scale")
                    .param("space", Value::Enum(space.into()))
                    .out("Displacement", "displacement"),
            )
        }
        "ShaderNodeNormal" => {
            let direction = n
                .output("Normal")
                .map(|socket| socket.vector())
                .unwrap_or([0., 0., 1.]);
            Some(
                Definition::new("normal")
                    .param("direction", Value::F3(direction))
                    .input("Normal", "normal")
                    .out("Dot", "dot")
                    .out("Normal", "normal"),
            )
        }
        _ => None,
    }
}
