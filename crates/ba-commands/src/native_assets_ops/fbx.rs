//! FBX through the vendored writer and the `ufbx` reader. Geometry is written
//! in world space, Y up, in centimetres as FBX tools expect, and read back
//! into Z-up metres whatever the file's own axes and units are. Cameras and
//! lights are nodes of their own; motion is one animation stack per
//! animation, keyed or baked once a frame.
use super::model::{
    Camera, IDENTITY, Joint, Light, LightKind, Material, Mesh, Model, Motion, Projection, Skin,
    Target, Texture, Weights, matrix, z_up_to_y_up,
};
use glam::{DMat4, Mat4};
use std::collections::HashMap;
use std::path::Path;
use ufbx_write::{
    AttributeMapping, BLENDER_COMPAT_CREATOR, CoordinateAxes, CoordinateAxis, FBX_VERSION_7400,
    KEYFRAME_LINEAR, KTIME_SECOND, LightDecay, LightType, MaterialType, Node, PropType, Scene,
    Vec2, Vec3,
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

/// Blender's Z-up metres as FBX's Y-up: (x, y, z) becomes (x, z, -y).
fn y_up(m: Mat4) -> DMat4 {
    z_up_to_y_up().as_dmat4() * m.as_dmat4()
}

/// Translation in centimetres, XYZ Euler rotation in degrees and scale.
fn pose(m: DMat4) -> Option<[Vec3; 3]> {
    let (scale, rotation, translation) = m.to_scale_rotation_translation();
    if !(scale.is_finite() && rotation.is_finite() && translation.is_finite()) {
        return None;
    }
    let (z, y, x) = rotation.normalize().to_euler(glam::EulerRot::ZYX);
    let vec3 = |v: glam::DVec3| Vec3 {
        x: v.x,
        y: v.y,
        z: v.z,
    };
    Some([
        vec3(translation * 100.),
        vec3(glam::DVec3::new(x, y, z).map(f64::to_degrees)),
        vec3(scale),
    ])
}

fn place(fbx: &mut Scene, node: Node, m: DMat4) -> Result<(), String> {
    let [translation, rotation, scale] = pose(m).ok_or("an object has a non-finite transform")?;
    fbx.node_set_translation(node, translation);
    fbx.node_set_rotation(node, rotation);
    fbx.node_set_scaling(node, scale);
    Ok(())
}

/// An FBX camera looks down its +X and a light down its -Y, where Blender's
/// look down -Z.
fn camera_axes() -> DMat4 {
    DMat4::from_rotation_y(std::f64::consts::FRAC_PI_2)
}

fn light_axes() -> DMat4 {
    DMat4::from_rotation_x(std::f64::consts::FRAC_PI_2)
}

const MM_TO_INCH: f64 = 1.0 / 25.4;
/// The film a camera is written with, in millimetres.
const FILM: (f64, f64) = (36., 24.);

fn write_camera(fbx: &mut Scene, camera: &Camera) -> Result<Node, String> {
    let node = fbx.create_node(&camera.name);
    place(fbx, node, y_up(matrix(&camera.transform)) * camera_axes())?;
    let id = fbx.create_camera(node, &camera.name).0;
    fbx.set_real(id, "FilmWidth", FILM.0 * MM_TO_INCH)?;
    fbx.set_real(id, "FilmHeight", FILM.1 * MM_TO_INCH)?;
    fbx.set_real(id, "FilmAspectRatio", FILM.0 / FILM.1)?;
    fbx.set_int(id, "AspectRatioMode", 2)?;
    fbx.set_real(id, "AspectWidth", FILM.0)?;
    fbx.set_real(id, "AspectHeight", FILM.1)?;
    match camera.projection {
        Projection::Perspective { yfov } => {
            // The lens that sees `yfov` over the film's height.
            let tangent = (f64::from(yfov) * 0.5).tan();
            let across = 2. * (tangent * FILM.0 / FILM.1).atan();
            fbx.set_int(id, "CameraProjectionType", 0)?;
            fbx.set_int(id, "ApertureMode", 3)?;
            fbx.set_real(id, "FocalLength", FILM.1 * 0.5 / tangent)?;
            fbx.set_real(id, "FieldOfView", across.to_degrees())?;
            fbx.set_real(id, "FieldOfViewX", across.to_degrees())?;
            fbx.set_real(id, "FieldOfViewY", f64::from(yfov).to_degrees())?;
        }
        Projection::Orthographic { xmag, ymag } => {
            fbx.set_int(id, "CameraProjectionType", 1)?;
            fbx.set_real(id, "OrthoZoom", 2. * f64::from(xmag.max(ymag)))?;
        }
    }
    fbx.set_real(id, "NearPlane", f64::from(camera.near) * 100.)?;
    if let Some(far) = camera.far {
        fbx.set_real(id, "FarPlane", f64::from(far) * 100.)?;
    }
    Ok(node)
}

/// Watts over 4π steradians, or over a square metre for a sun, at 683 lm/W.
fn watts(light: &Light) -> f64 {
    let sphere = if light.kind == LightKind::Sun {
        1.
    } else {
        4. * std::f64::consts::PI
    };
    f64::from(light.intensity) * sphere / 683.
}

fn write_light(fbx: &mut Scene, light: &Light) -> Result<Node, String> {
    let node = fbx.create_node(&light.name);
    place(fbx, node, y_up(matrix(&light.transform)) * light_axes())?;
    let handle = fbx.create_light(node, &light.name);
    fbx.light_set_type(
        handle,
        match light.kind {
            LightKind::Point => LightType::Point,
            LightKind::Sun => LightType::Directional,
            LightKind::Spot { .. } => LightType::Spot,
            LightKind::Area => LightType::Area,
        },
    );
    let [r, g, b] = light.color.map(f64::from);
    fbx.light_set_color(handle, Vec3 { x: r, y: g, z: b });
    // Blender's convention: a watt is 100 units of FBX intensity.
    fbx.light_set_intensity(handle, watts(light) * 100.);
    fbx.light_set_decay(handle, LightDecay::Quadratic);
    if let LightKind::Spot { inner, outer } = light.kind {
        fbx.light_set_outer_angle(handle, f64::from(outer * 2.).to_degrees());
        fbx.light_set_inner_angle(handle, f64::from(inner * 2.).to_degrees());
    }
    Ok(node)
}

/// Key each moved node once a frame, one animation stack per animation.
fn write_motions(
    fbx: &mut Scene,
    model: &Model,
    nodes: &HashMap<Target, Node>,
    fps: f64,
) -> Result<(), String> {
    let ticks = |frame: f64| (frame / fps * KTIME_SECOND as f64).round() as i64;
    for (index, name) in model.animations.iter().enumerate() {
        let motions: Vec<&Motion> = model
            .motions
            .iter()
            .filter(|motion| motion.animation == index && nodes.contains_key(&motion.target))
            .collect();
        if motions.is_empty() {
            continue;
        }
        let stack = fbx.create_anim_stack(name);
        let layer = fbx.create_anim_layer(stack, "Layer");
        let (mut begin, mut end) = (f64::INFINITY, f64::NEG_INFINITY);
        for motion in motions {
            let node = nodes[&motion.target];
            let first = f64::from(motion.first_frame);
            begin = begin.min(first);
            end = end.max(first + motion.transforms.len().saturating_sub(1) as f64);
            // A mesh's vertices are already where its rest transform puts
            // them: its node carries only the motion away from there.
            let frame_matrix = |transform: &[f32; 12]| match motion.target {
                Target::Mesh(mesh) => {
                    let rest = y_up(model.meshes[mesh].matrix());
                    y_up(matrix(transform)) * rest.inverse()
                }
                Target::Camera(_) => y_up(matrix(transform)) * camera_axes(),
                Target::Light(_) => y_up(matrix(transform)) * light_axes(),
            };
            let mut poses = Vec::with_capacity(motion.transforms.len());
            let mut previous: Option<Vec3> = None;
            for transform in &motion.transforms {
                let [translation, mut rotation, scale] = pose(frame_matrix(transform))
                    .ok_or("an animated object has a non-finite transform")?;
                // An angle stays within half a turn of the frame before it.
                if let Some(before) = previous {
                    let near =
                        |angle: f64, before: f64| angle - ((angle - before) / 360.).round() * 360.;
                    rotation = Vec3 {
                        x: near(rotation.x, before.x),
                        y: near(rotation.y, before.y),
                        z: near(rotation.z, before.z),
                    };
                }
                previous = Some(rotation);
                poses.push([translation, rotation, scale]);
            }
            let props = [
                fbx.node_animate_translation(node, layer)?,
                fbx.node_animate_rotation(node, layer)?,
                fbx.node_animate_scaling(node, layer)?,
            ];
            for (channel, prop) in props.into_iter().enumerate() {
                for (offset, pose) in poses.iter().enumerate() {
                    let time = ticks(first + offset as f64);
                    fbx.anim_add_keyframe_vec3(prop, time, pose[channel], KEYFRAME_LINEAR);
                }
                fbx.anim_finish_keyframes(prop);
            }
        }
        fbx.anim_stack_set_time_range(stack, ticks(begin), ticks(end));
        if index == 0 {
            fbx.set_active_anim_stack(stack);
        }
    }
    Ok(())
}
/// Write every mesh, camera and light as one node each to `path`, with the
/// model's motions; returns the file's bytes.
pub fn write(model: &Model, path: &Path) -> Result<u64, String> {
    write_at(model, path, 24.)
}

/// [`write`], with the frame rate the model's motions are keyed at.
pub fn write_at(model: &Model, path: &Path, fps: f64) -> Result<u64, String> {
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
    let mut nodes: HashMap<Target, Node> = HashMap::new();
    for (index, source) in model.meshes.iter().enumerate() {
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
        nodes.insert(Target::Mesh(index), node);
    }
    for (index, camera) in model.cameras.iter().enumerate() {
        nodes.insert(Target::Camera(index), write_camera(&mut fbx, camera)?);
    }
    for (index, light) in model.lights.iter().enumerate() {
        nodes.insert(Target::Light(index), write_light(&mut fbx, light)?);
    }
    if !(fps.is_finite() && fps > 0.) {
        return Err("the frame rate is not positive".into());
    }
    write_motions(&mut fbx, model, &nodes, fps)?;
    fbx.prepare(false);
    let errors = fbx.take_errors();
    if let Some(error) = fbx.fatal_error().or_else(|| errors.into_iter().next()) {
        return Err(error);
    }
    fbx.save_file(path, FBX_VERSION_7400, false, Some(BLENDER_COMPAT_CREATOR))
}

fn affine(m: &ufbx::Matrix) -> [f32; 12] {
    [
        m.m00, m.m01, m.m02, m.m03, m.m10, m.m11, m.m12, m.m13, m.m20, m.m21, m.m22, m.m23,
    ]
    .map(|v| v as f32)
}

/// The node's camera or light, with the transform Blender's axes give it.
fn read_optics(node: &ufbx::Node, index: usize, model: &mut Model) -> Option<Target> {
    let name: &str = node.element.name.as_ref();
    let transform = affine(&node.node_to_world);
    if let Some(camera) = node.camera.as_ref() {
        let projection = if camera.projection_mode == ufbx::ProjectionMode::Orthographic {
            Projection::Orthographic {
                xmag: (camera.orthographic_size.x * 0.5) as f32,
                ymag: (camera.orthographic_size.y * 0.5) as f32,
            }
        } else {
            Projection::Perspective {
                yfov: camera.field_of_view_deg.y.to_radians() as f32,
            }
        };
        model.cameras.push(Camera {
            name: if name.is_empty() {
                format!("Camera_{index}")
            } else {
                name.to_owned()
            },
            transform,
            projection,
            near: camera.near_plane as f32,
            far: Some(camera.far_plane as f32),
        });
        return Some(Target::Camera(model.cameras.len() - 1));
    }
    let light = node.light.as_ref()?;
    let kind = match light.type_ {
        ufbx::LightType::Directional => LightKind::Sun,
        ufbx::LightType::Spot => {
            let outer = (light.outer_angle * 0.5).to_radians() as f32;
            LightKind::Spot {
                inner: ((light.inner_angle * 0.5).to_radians() as f32).min(outer),
                outer,
            }
        }
        ufbx::LightType::Area => LightKind::Area,
        _ => LightKind::Point,
    };
    let sphere = if kind == LightKind::Sun {
        1.
    } else {
        4. * std::f64::consts::PI
    };
    model.lights.push(Light {
        name: if name.is_empty() {
            format!("Light_{index}")
        } else {
            name.to_owned()
        },
        transform,
        kind,
        color: [light.color.x, light.color.y, light.color.z].map(|v| v as f32),
        // One unit of intensity is Blender's watt.
        intensity: (light.intensity * 683. / sphere) as f32,
        range: None,
    });
    Some(Target::Light(model.lights.len() - 1))
}

fn dmat(m: &ufbx::Matrix) -> DMat4 {
    DMat4::from_cols_array(&[
        m.m00, m.m10, m.m20, 0., m.m01, m.m11, m.m21, 0., m.m02, m.m12, m.m22, 0., m.m03, m.m13,
        m.m23, 1.,
    ])
}

/// Move a skinned mesh's vertices and normals to where the bind pose holds
/// them in the world, by the weighted sum of its bones' bind matrices, and
/// leave the mesh no transform of its own. A vertex no bone holds stays where
/// `unheld`, the mesh node's transform, puts it.
fn bind(mesh: &mut Mesh, bound: &[DMat4], unheld: DMat4) -> Result<(), String> {
    let mut blends = Vec::with_capacity(mesh.weights.len());
    for held in &mesh.weights {
        let total: f64 = held.iter().map(|(_, weight)| f64::from(*weight)).sum();
        let mut blend = if total > 0. { DMat4::ZERO } else { unheld };
        if total > 0. {
            for &(joint, weight) in held {
                blend += bound[joint as usize] * (f64::from(weight) / total);
            }
        }
        if !blend.is_finite() {
            return Err(format!(
                "the skin of '{}' has a non-finite bind matrix",
                mesh.name
            ));
        }
        blends.push(blend);
    }
    for (position, blend) in mesh.positions.iter_mut().zip(&blends) {
        let moved = blend.transform_point3(glam::DVec3::from(position.map(f64::from)));
        *position = moved.as_vec3().to_array();
    }
    for (normal, &corner) in mesh.normals.iter_mut().zip(&mesh.corners) {
        let blend = blends[corner as usize];
        let turned = blend.transform_vector3(glam::DVec3::from(normal.map(f64::from)));
        *normal = turned.normalize_or_zero().as_vec3().to_array();
    }
    mesh.transform = IDENTITY;
    Ok(())
}

/// The deformer's bones at their bind pose as a [`Skin`], each vertex's
/// joints and weights, and each bone's matrix from the geometry to the world
/// at the bind pose.
fn read_skin(
    name: &str,
    deformer: &ufbx::SkinDeformer,
    vertices: usize,
) -> Result<(Skin, Weights, Vec<DMat4>), String> {
    let clusters: Vec<_> = deformer
        .clusters
        .iter()
        .filter_map(|cluster| cluster.bone_node.as_ref().map(|bone| (cluster, bone)))
        .collect();
    let slot_of = |id: u32| {
        clusters
            .iter()
            .position(|(_, bone)| bone.element.element_id == id)
    };
    let head = |slot: usize| {
        let m = &clusters[slot].0.bind_to_world;
        glam::DVec3::new(m.m03, m.m13, m.m23)
    };
    let mut parents = Vec::with_capacity(clusters.len());
    for (_, bone) in &clusters {
        // The nearest ancestor that is a bone of this skin.
        let mut ancestor = bone.parent.as_ref();
        let mut parent = None;
        while let Some(node) = ancestor {
            if let Some(slot) = slot_of(node.element.element_id) {
                parent = Some(slot);
                break;
            }
            ancestor = node.parent.as_ref();
        }
        parents.push(parent);
    }
    let mut joints = Vec::with_capacity(clusters.len());
    for (slot, (cluster, bone)) in clusters.iter().enumerate() {
        let start = head(slot);
        let children: Vec<usize> = (0..clusters.len())
            .filter(|&other| parents[other] == Some(slot))
            .collect();
        // A bone reaches its only child; otherwise it runs along its own Y
        // for as far as its parent is away.
        let tail = match children[..] {
            [child] if head(child).distance(start) > 1e-4 => head(child),
            _ => {
                let reach = parents[slot]
                    .map(|parent| head(parent).distance(start))
                    .filter(|reach| *reach > 1e-4)
                    .unwrap_or(0.1);
                let m = &cluster.bind_to_world;
                let along = glam::DVec3::new(m.m01, m.m11, m.m21).normalize_or_zero();
                let along = if along == glam::DVec3::ZERO {
                    glam::DVec3::Z
                } else {
                    along
                };
                start + along * reach
            }
        };
        if !(start.is_finite() && tail.is_finite()) {
            return Err(format!("the skin of '{name}' has a non-finite bone"));
        }
        let label: &str = bone.element.name.as_ref();
        joints.push(Joint {
            name: if label.is_empty() {
                format!("Bone_{slot}")
            } else {
                label.to_owned()
            },
            head: start.as_vec3().to_array(),
            tail: tail.as_vec3().to_array(),
            parent: parents[slot],
        });
    }
    let mut weights = vec![Vec::new(); vertices];
    for (slot, (cluster, _)) in clusters.iter().enumerate() {
        for (&vertex, &weight) in cluster.vertices.iter().zip(cluster.weights.iter()) {
            let held = weights
                .get_mut(vertex as usize)
                .ok_or_else(|| format!("the skin of '{name}' weights a vertex it has not got"))?;
            if weight.is_finite() && weight > 0. {
                held.push((slot as u32, weight.min(1.) as f32));
            }
        }
    }
    let skin = Skin {
        name: format!("{name}_Armature"),
        joints,
    };
    // Where each bone held the geometry when it was bound.
    let bound = clusters
        .iter()
        .map(|(cluster, _)| dmat(&cluster.bind_to_world) * dmat(&cluster.geometry_to_bone))
        .collect();
    Ok((skin, weights, bound))
}
/// Bake each animation stack to the world transform of every object it moves,
/// once a frame.
fn read_motions(
    scene: &ufbx::Scene,
    placed: &[(usize, Target)],
    fps: f64,
    model: &mut Model,
) -> Result<(), String> {
    for stack in scene.anim_stacks.iter() {
        let name: &str = stack.element.name.as_ref();
        let (begin, end) = (stack.time_begin, stack.time_end);
        if !(begin.is_finite() && end.is_finite() && end >= begin) {
            continue;
        }
        let first = (begin * fps + 1e-3).floor() as i64;
        let last = ((end * fps - 1e-3).ceil() as i64).max(first);
        let first_frame = i32::try_from(first)
            .map_err(|_| format!("animation '{name}' starts outside the frame range"))?;
        i32::try_from(last)
            .map_err(|_| format!("animation '{name}' ends outside the frame range"))?;
        let mut series: Vec<Vec<[f32; 12]>> = vec![Vec::new(); placed.len()];
        for frame in first..=last {
            let pose = ufbx::evaluate_scene(
                scene,
                &stack.anim,
                frame as f64 / fps,
                ufbx::EvaluateOpts::default(),
            )
            .map_err(|e| {
                format!(
                    "cannot evaluate animation '{name}': {}",
                    e.description.as_ref() as &str
                )
            })?;
            for ((node, target), transforms) in placed.iter().zip(&mut series) {
                let node = pose
                    .nodes
                    .get(*node)
                    .ok_or("an animated FBX scene lost a node")?;
                transforms.push(affine(match target {
                    Target::Mesh(_) => &node.geometry_to_world,
                    Target::Camera(_) | Target::Light(_) => &node.node_to_world,
                }));
            }
        }
        let index = model.animations.len();
        let mut moved = false;
        for ((_, target), transforms) in placed.iter().zip(series) {
            if transforms.iter().flatten().any(|v| !v.is_finite()) {
                return Err(format!("animation '{name}' has a non-finite transform"));
            }
            let still = transforms.windows(2).all(|pair| {
                pair[0]
                    .iter()
                    .zip(pair[1])
                    .all(|(a, b)| (a - b).abs() <= 1e-6 * a.abs().max(1.))
            });
            if !still {
                moved = true;
                model.motions.push(Motion {
                    animation: index,
                    target: *target,
                    first_frame,
                    transforms,
                });
            }
        }
        if moved {
            model.animations.push(if name.is_empty() {
                format!("Animation_{index}")
            } else {
                name.to_owned()
            });
        }
    }
    Ok(())
}
/// Read every mesh instance of a binary or ASCII FBX file.
pub fn read(bytes: &[u8]) -> Result<Model, String> {
    read_at(bytes, 24.)
}

/// [`read`], with the frame rate the file's animation is baked at.
pub fn read_at(bytes: &[u8], fps: f64) -> Result<Model, String> {
    // Blender's camera and light look down -Z with +Y up.
    let optic_axes = ufbx::CoordinateAxes {
        right: ufbx::CoordinateAxis::PositiveX,
        up: ufbx::CoordinateAxis::PositiveY,
        front: ufbx::CoordinateAxis::PositiveZ,
    };
    let options = ufbx::LoadOpts {
        target_axes: ufbx::CoordinateAxes::right_handed_z_up(),
        target_unit_meters: 1.0,
        // Geometry is converted, so nodes carry only their own transforms.
        space_conversion: ufbx::SpaceConversion::ModifyGeometry,
        index_error_handling: ufbx::IndexErrorHandling::AbortLoading,
        use_blender_pbr_material: true,
        target_camera_axes: optic_axes,
        target_light_axes: optic_axes,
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
        // A TIFF is kept as the PNG a document's image can be read from.
        let converted = super::image::is_tiff(bytes)
            .then(|| super::image::tiff_to_png(bytes).ok())
            .flatten();
        let bytes = converted.as_deref().unwrap_or(bytes);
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
        let name = match (&converted, name.rsplit_once('.')) {
            (Some(_), Some((stem, _))) => format!("{stem}.png"),
            _ => name.to_owned(),
        };
        model.textures.push(Texture {
            name,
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
    let mut placed: Vec<(usize, Target)> = Vec::new();
    for (node_index, node) in scene.nodes.iter().enumerate() {
        if let Some(target) = read_optics(node, node_index, &mut model) {
            placed.push((node_index, target));
        }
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
            if let Some(deformer) = source.skin_deformers.iter().next()
                && deformer.clusters.iter().any(|c| c.bone_node.is_some())
            {
                let (skin, weights, bound) = read_skin(&mesh.name, deformer, mesh.positions.len())?;
                mesh.skin = Some(model.skins.len());
                mesh.weights = weights;
                bind(&mut mesh, &bound, dmat(&node.geometry_to_world))?;
                model.skins.push(skin);
            } else {
                // A skinned mesh is placed by its joints, not by its node.
                placed.push((node_index, Target::Mesh(model.meshes.len())));
            }
            model.meshes.push(mesh);
        }
    }
    model.sanitize()?;
    // A mesh left without faces is dropped; what named it follows.
    let mut kept = Vec::with_capacity(model.meshes.len());
    let mut next = 0;
    for mesh in &model.meshes {
        kept.push((mesh.face_count() > 0).then_some(next));
        next += usize::from(mesh.face_count() > 0);
    }
    model.meshes.retain(|mesh| mesh.face_count() > 0);
    placed.retain_mut(|(_, target)| match target {
        Target::Mesh(index) => match kept[*index] {
            Some(now) => {
                *index = now;
                true
            }
            None => false,
        },
        _ => true,
    });
    if model.meshes.is_empty() && model.cameras.is_empty() && model.lights.is_empty() {
        return Err("the FBX file has no polygon mesh, camera or light".into());
    }
    if !(fps.is_finite() && fps > 0.) {
        return Err("the frame rate to bake the animation at is not positive".into());
    }
    read_motions(&scene, &placed, fps, &mut model)?;
    if !model.skins.is_empty() && scene.anim_stacks.iter().next().is_some() {
        model
            .warnings
            .push("bone animation is not imported: skinned meshes keep their bind pose".into());
    }
    Ok(model)
}
