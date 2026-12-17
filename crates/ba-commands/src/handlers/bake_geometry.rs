//! Geometry extraction for the GPU bake maps handler (`bake.maps`).
//!
//! The low mesh is read in its own object space, with loop-triangle corners so
//! UV seams and split/custom normals survive. High and explicit cage meshes are
//! transformed into that same low object space (positions by the full relative
//! transform, normals by its inverse transpose). An explicit cage must have the
//! same triangle corners as the low mesh; cage triangles and corners are matched
//! to the low triangle order so the baker can pair them index for index.

use super::asset::{ObjectModeGuard, rna::R};
use ba_bake_gpu::{Corner, Triangle};
use ba_protocol::{CommandError, ErrorCode};
use blender_sys::BlenderEngine;
use glam::{Mat4, Vec3};
use std::collections::HashMap;

type Result<T> = std::result::Result<T, CommandError>;
type Geometry = (Vec<Triangle>, Option<Vec<Triangle>>, Option<Vec<Triangle>>);

struct Extracted {
    triangles: Vec<Triangle>,
    /// Loop vertex indices per triangle corner, used to pair an explicit cage.
    topology: Vec<[i32; 3]>,
}

struct ColorLayer {
    point: bool,
    data: Vec<f32>,
}

fn failed(role: &str, name: &str, error: impl std::fmt::Display) -> CommandError {
    CommandError::new(
        ErrorCode::BlenderError,
        format!("Reading {role} mesh '{name}': {error}"),
    )
}

fn source(
    objects: R,
    graph: R,
    role: &str,
    name: &str,
) -> std::result::Result<(R, Mat4), CommandError> {
    let object = objects
        .named(name)
        .map_err(|error| failed(role, name, error))?
        .ok_or_else(|| {
            CommandError::new(
                ErrorCode::NotFound,
                format!("{role} object '{name}' not found"),
            )
            .with_hint("Run scene.inspect to list object names.")
        })?;
    let kind = object
        .string("type")
        .map_err(|error| failed(role, name, error))?;
    if kind != "MESH" {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            format!("{role} object '{name}' is a {kind} object, not a mesh"),
        )
        .with_hint("Pass a mesh object name for low, high and cage."));
    }
    let evaluated = object
        .call("evaluated_get", &[graph])
        .map_err(|error| failed(role, name, error))?;
    let world = evaluated
        .matrix("matrix_world")
        .map_err(|error| failed(role, name, error))?;
    let mesh = evaluated
        .ptr("data")
        .map_err(|error| failed(role, name, error))?;
    Ok((mesh, world))
}

/// The transform taking a source object's local coordinates into low object space and its
/// inverse-transpose normal matrix.
fn to_low_space(
    low_world: Mat4,
    source_world: Mat4,
    role: &str,
    name: &str,
    low_name: &str,
) -> std::result::Result<(Mat4, Mat4), CommandError> {
    let low_inverse = low_world.inverse();
    if !low_world.is_finite() || !low_inverse.is_finite() || low_world.determinant() == 0.0 {
        return Err(CommandError::new(
            ErrorCode::ValidationError,
            format!(
                "Low object '{low_name}' has a singular transform; cannot transform {role} object '{name}' into its object space"
            ),
        )
        .with_hint("Give the low mesh a non-zero, invertible object transform."));
    }
    let transform = low_inverse * source_world;
    let inverse = transform.inverse();
    if !transform.is_finite() || !inverse.is_finite() || transform.determinant() == 0.0 {
        return Err(CommandError::new(
            ErrorCode::ValidationError,
            format!(
                "{role} object '{name}' has a singular transform relative to the low object; cannot transform its normals"
            ),
        )
        .with_hint("Give the high and cage meshes non-zero, invertible object transforms."));
    }
    Ok((transform, inverse.transpose()))
}

fn unit(value: Vec3) -> [f32; 3] {
    let length = value.length();
    if length.is_finite() && length > 1e-12 {
        (value / length).to_array()
    } else {
        Vec3::Z.to_array()
    }
}

fn read_mesh(
    mesh: R,
    transform: Option<(Mat4, Mat4)>,
    want_uv: bool,
) -> std::result::Result<Extracted, String> {
    mesh.invoke("calc_loop_triangles")?;

    let vertices = mesh.ptr("vertices")?;
    let positions = vertices.floats("co", 3)?;
    if !positions.len().is_multiple_of(3) {
        return Err(format!(
            "vertex coordinates have {} values, not XYZ triples",
            positions.len()
        ));
    }
    let vertex_count = positions.len() / 3;

    let loops = mesh.ptr("loops")?;
    let loop_vertices = loops.ints("vertex_index", 1)?;
    let loop_count = loop_vertices.len();
    if loop_count != loops.len()? {
        return Err(format!(
            "loop vertex indices have {} values for {} loops",
            loop_vertices.len(),
            loops.len()?
        ));
    }
    if loop_vertices
        .iter()
        .any(|&index| index < 0 || index as usize >= vertex_count)
    {
        return Err("loop vertex index is outside the vertex array".into());
    }

    let loop_triangles = mesh.ptr("loop_triangles")?;
    let triangle_loops = loop_triangles.ints("loops", 3)?;
    if !triangle_loops.len().is_multiple_of(3) {
        return Err(format!(
            "loop triangle corners have {} values, not triples",
            triangle_loops.len()
        ));
    }
    let triangle_count = triangle_loops.len() / 3;
    if triangle_count != loop_triangles.len()? {
        return Err(format!(
            "loop triangles have {triangle_count} triangles for {} entries",
            loop_triangles.len()?
        ));
    }
    if triangle_loops
        .iter()
        .any(|&index| index < 0 || index as usize >= loop_count)
    {
        return Err("loop triangle corner is outside the loop array".into());
    }

    let mut corner_normals = mesh.ptr("corner_normals")?.floats("vector", 3)?;
    if corner_normals.len() != loop_count * 3 {
        let vertex_normals = mesh.ptr("vertex_normals")?.floats("vector", 3)?;
        if vertex_normals.len() != vertex_count * 3 {
            return Err(format!(
                "corner normals have {} values for {loop_count} loops",
                corner_normals.len()
            ));
        }
        corner_normals = vec![0.; loop_count * 3];
        for (loop_index, &vertex_index) in loop_vertices.iter().enumerate() {
            let source = vertex_index as usize * 3;
            let target = loop_index * 3;
            corner_normals[target..target + 3].copy_from_slice(&vertex_normals[source..source + 3]);
        }
    }

    let uvs = if want_uv {
        let layers = mesh.ptr("uv_layers")?;
        let items = layers.items()?;
        let Some(&first) = items.first() else {
            return Err("the mesh has no UV map".into());
        };
        let layer = items
            .iter()
            .copied()
            .find(|layer| layer.boolean("active_render").unwrap_or(false))
            .or_else(|| layers.opt("active").ok().flatten())
            .unwrap_or(first);
        let mut data = layer.ptr("uv")?.floats("vector", 2)?;
        if data.is_empty() && loop_count != 0 {
            let name = layer.string("name")?;
            if let Some(attribute) = mesh.ptr("attributes")?.named(&name)? {
                data = attribute.ptr("data")?.floats("vector", 2)?;
            }
        }
        if data.len() != loop_count * 2 {
            return Err(format!(
                "UV layer '{}' has {} values for {loop_count} loops",
                layer.string("name").unwrap_or_default(),
                data.len()
            ));
        }
        data
    } else {
        Vec::new()
    };

    let colors = {
        let attributes = mesh.ptr("color_attributes")?;
        let attribute = match attributes.opt("active_color")? {
            Some(attribute) => Some(attribute),
            None => attributes.items()?.into_iter().next(),
        };
        match attribute {
            Some(attribute) => {
                let domain = attribute.string("domain")?;
                let point = match domain.as_str() {
                    "POINT" => true,
                    "CORNER" => false,
                    _ => {
                        return Err(format!(
                            "color attribute '{}' has unsupported domain '{domain}'",
                            attribute.string("name").unwrap_or_default()
                        ));
                    }
                };
                let data = attribute.ptr("data")?.floats("color", 4)?;
                let count = if point { vertex_count } else { loop_count };
                if data.len() != count * 4 {
                    return Err(format!(
                        "color attribute '{}' has {} values, expected {}",
                        attribute.string("name").unwrap_or_default(),
                        data.len(),
                        count * 4
                    ));
                }
                Some(ColorLayer { point, data })
            }
            None => None,
        }
    };

    let materials = loop_triangles.ints("material_index", 1)?;
    if materials.len() != triangle_count {
        return Err(format!(
            "loop triangles have {} material indices for {triangle_count} triangles",
            materials.len()
        ));
    }

    let mut triangles = Vec::with_capacity(triangle_count);
    let mut topology = Vec::with_capacity(triangle_count);
    for (triangle_index, material) in materials.into_iter().enumerate() {
        let base = triangle_index * 3;
        let corner = |offset: usize| -> Corner {
            let loop_index = triangle_loops[base + offset] as usize;
            let vertex_index = loop_vertices[loop_index] as usize;
            let position = Vec3::from_array([
                positions[vertex_index * 3],
                positions[vertex_index * 3 + 1],
                positions[vertex_index * 3 + 2],
            ]);
            let normal = Vec3::from_array([
                corner_normals[loop_index * 3],
                corner_normals[loop_index * 3 + 1],
                corner_normals[loop_index * 3 + 2],
            ]);
            let (position, normal) = match transform {
                Some((to_low, normals)) => (
                    to_low.transform_point3(position).to_array(),
                    unit(normals.transform_vector3(normal)),
                ),
                None => (position.to_array(), unit(normal)),
            };
            let uv = if want_uv {
                [uvs[loop_index * 2], uvs[loop_index * 2 + 1]]
            } else {
                [0., 0.]
            };
            let color = match &colors {
                Some(layer) => {
                    let index = if layer.point {
                        vertex_index
                    } else {
                        loop_index
                    } * 4;
                    [
                        layer.data[index],
                        layer.data[index + 1],
                        layer.data[index + 2],
                    ]
                }
                None => [1., 1., 1.],
            };
            Corner {
                position,
                normal,
                uv,
                color,
            }
        };
        triangles.push(Triangle {
            corners: [corner(0), corner(1), corner(2)],
            material: u32::try_from(material).unwrap_or(0),
        });
        topology.push([
            loop_vertices[triangle_loops[base] as usize],
            loop_vertices[triangle_loops[base + 1] as usize],
            loop_vertices[triangle_loops[base + 2] as usize],
        ]);
    }
    Ok(Extracted {
        triangles,
        topology,
    })
}

fn cyclic_rotation(low: [i32; 3], cage: [i32; 3]) -> Option<usize> {
    (0..3).find(|&rotation| {
        cage[rotation] == low[0]
            && cage[(rotation + 1) % 3] == low[1]
            && cage[(rotation + 2) % 3] == low[2]
    })
}

fn cage_error(low: &str, cage: &str, detail: impl std::fmt::Display) -> CommandError {
    CommandError::new(
        ErrorCode::ValidationError,
        format!("Cage object '{cage}' does not match low object '{low}': {detail}"),
    )
    .with_hint(
        "Use an explicit cage object with the same vertices, faces and triangle corners as the low mesh.",
    )
}

fn match_cage(
    low: &Extracted,
    cage: Extracted,
    low_name: &str,
    cage_name: &str,
) -> Result<Vec<Triangle>> {
    if cage.triangles.len() != low.triangles.len() {
        return Err(cage_error(
            low_name,
            cage_name,
            format!(
                "it has {} triangles but the low mesh has {}",
                cage.triangles.len(),
                low.triangles.len()
            ),
        ));
    }
    let mut buckets: HashMap<[i32; 3], Vec<usize>> = HashMap::new();
    for (index, corners) in cage.topology.iter().enumerate() {
        let mut key = *corners;
        key.sort_unstable();
        buckets.entry(key).or_default().push(index);
    }
    let mut matched = Vec::with_capacity(low.triangles.len());
    for (low_index, low_corners) in low.topology.iter().enumerate() {
        let mut key = *low_corners;
        key.sort_unstable();
        let candidates = buckets.get_mut(&key).ok_or_else(|| {
            cage_error(
                low_name,
                cage_name,
                format!("no cage triangle matches low triangle {low_index}"),
            )
        })?;
        let position = candidates
            .iter()
            .position(|&index| cyclic_rotation(*low_corners, cage.topology[index]).is_some())
            .ok_or_else(|| {
                cage_error(
                    low_name,
                    cage_name,
                    format!(
                        "low triangle {low_index} has reversed or mismatched corner order in the cage"
                    ),
                )
            })?;
        let cage_index = candidates.remove(position);
        let rotation = cyclic_rotation(*low_corners, cage.topology[cage_index]).unwrap_or(0);
        let mut triangle = cage.triangles[cage_index];
        if rotation != 0 {
            triangle.corners = [
                triangle.corners[rotation],
                triangle.corners[(rotation + 1) % 3],
                triangle.corners[(rotation + 2) % 3],
            ];
        }
        matched.push(triangle);
    }
    Ok(matched)
}

pub(super) fn geometry(
    engine: &BlenderEngine,
    low: &str,
    high: Option<&str>,
    cage: Option<&str>,
) -> Result<Geometry> {
    let names: Vec<_> = [Some(low), high, cage]
        .into_iter()
        .flatten()
        .map(str::to_owned)
        .collect();
    super::scene::with_viewport_enabled(engine, &names, || {
        let mut guard =
            ObjectModeGuard::enter(engine, Some(low)).map_err(|e| failed("low", low, e))?;
        let result = read_evaluated(engine, low, high, cage);
        guard.restore().map_err(|e| failed("low", low, e))?;
        result
    })
}

fn read_evaluated(
    engine: &BlenderEngine,
    low: &str,
    high: Option<&str>,
    cage: Option<&str>,
) -> Result<Geometry> {
    engine.depsgraph_update().map_err(|error| {
        CommandError::new(
            ErrorCode::BlenderError,
            format!("Updating the depsgraph before bake: {}", error.message),
        )
    })?;
    let objects = R::context()
        .and_then(|c| c.ptr("scene"))
        .and_then(|data| data.ptr("objects"))
        .map_err(|error| failed("scene", low, error))?;
    let graph = R::context()
        .and_then(|context| context.call("evaluated_depsgraph_get", &[]))
        .map_err(|error| failed("scene", low, error))?;

    let (low_mesh, low_world) = source(objects, graph, "Low", low)?;
    let low_geometry =
        read_mesh(low_mesh, None, true).map_err(|error| failed("low", low, error))?;
    if low_geometry.triangles.is_empty() {
        return Err(CommandError::new(
            ErrorCode::ValidationError,
            format!("Low object '{low}' has no faces to bake"),
        )
        .with_hint("Give the low mesh at least one face and a UV map."));
    }

    let high_geometry = match high {
        Some(name) => {
            let (mesh, world) = source(objects, graph, "High", name)?;
            let transform = to_low_space(low_world, world, "high", name, low)?;
            let extracted = read_mesh(mesh, Some(transform), false)
                .map_err(|error| failed("high", name, error))?;
            if extracted.triangles.is_empty() {
                return Err(CommandError::new(
                    ErrorCode::ValidationError,
                    format!("High object '{name}' has no faces to bake from"),
                )
                .with_hint("Give the high mesh at least one face."));
            }
            Some(extracted.triangles)
        }
        None => None,
    };

    let cage_geometry = match cage {
        Some(name) => {
            let (mesh, world) = source(objects, graph, "Cage", name)?;
            let transform = to_low_space(low_world, world, "cage", name, low)?;
            let extracted = read_mesh(mesh, Some(transform), false)
                .map_err(|error| failed("cage", name, error))?;
            Some(match_cage(&low_geometry, extracted, low, name)?)
        }
        None => None,
    };

    Ok((low_geometry.triangles, high_geometry, cage_geometry))
}
