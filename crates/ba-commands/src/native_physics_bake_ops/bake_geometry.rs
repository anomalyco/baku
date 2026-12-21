//! Geometry extraction for `bake.maps`.
//!
//! The low mesh is read in its own object space, one corner per evaluated triangle corner so
//! UV seams and split normals survive. High and explicit cage meshes are transformed into
//! that same low object space (positions by the full relative transform, normals by its
//! inverse transpose). An explicit cage must have the same triangle corners as the low mesh;
//! cage triangles and corners are matched to the low triangle order so the baker can pair
//! them index for index.

use super::{scene, xform};
use ba_bake_gpu::{Corner, Triangle};
use ba_blend::mesh::{Mesh, MeshDomain};
use ba_core::dom::{Handle, NativeEngine, eval::EvaluatedMesh};
use ba_protocol::{CommandError, ErrorCode};
use glam::{Mat4, Vec3};
use std::collections::HashMap;

type Result<T> = std::result::Result<T, CommandError>;
pub(super) type Geometry = (Vec<Triangle>, Option<Vec<Triangle>>, Option<Vec<Triangle>>);

/// How a mesh argument is named in messages.
#[derive(Clone, Copy)]
struct Role {
    title: &'static str,
    lower: &'static str,
}

const LOW: Role = Role {
    title: "Low",
    lower: "low",
};
const HIGH: Role = Role {
    title: "High",
    lower: "high",
};
const CAGE: Role = Role {
    title: "Cage",
    lower: "cage",
};

#[derive(Debug)]
struct Extracted {
    triangles: Vec<Triangle>,
    /// Vertex indices per triangle corner, used to pair an explicit cage.
    topology: Vec<[u32; 3]>,
}

/// What the authored mesh adds to an evaluated one: attributes the evaluated graph does not
/// carry, addressed through the authored face corner of each evaluated triangle corner.
#[derive(Default)]
struct Authored {
    /// The authored face corner of each evaluated triangle corner, when the evaluated mesh
    /// still has the authored vertices and faces.
    corners: Option<Vec<[usize; 3]>>,
    /// The UV map renders use, when it is not the one the evaluated mesh carries.
    render_uvs: Option<std::sync::Arc<[[f32; 2]]>>,
    color: Option<ColorLayer>,
    has_uv_map: bool,
}

/// The active colour attribute: one value per vertex (`point`) or per face corner.
struct ColorLayer {
    point: bool,
    values: Vec<[f32; 4]>,
}

fn failed(role: Role, name: &str, error: impl std::fmt::Display) -> CommandError {
    CommandError::new(
        ErrorCode::BlenderError,
        format!("Reading {} mesh '{name}': {error}", role.lower),
    )
}

/// The evaluated graph places an object it cannot decompose at the identity. A zero scale on
/// the object or on one of its parents is such a transform, and is singular.
fn collapsed(engine: &NativeEngine, object: Handle) -> Result<bool> {
    let mut at = Some(object);
    for _ in 0..64 {
        let Some(handle) = at else {
            break;
        };
        for path in ["scale", "delta_scale"] {
            let zero = engine
                .get_json(handle, path)
                .ok()
                .and_then(|value| {
                    value.as_array().map(|items| {
                        items
                            .iter()
                            .any(|item| item.as_f64().is_some_and(|component| component == 0.0))
                    })
                })
                .unwrap_or(false);
            if zero {
                return Ok(true);
            }
        }
        at = scene::parent(engine, handle)?;
    }
    Ok(false)
}

/// The scene object `name`, its evaluated mesh and its evaluated world matrix.
fn source(engine: &NativeEngine, role: Role, name: &str) -> Result<(Handle, EvaluatedMesh, Mat4)> {
    let object = scene::scene_objects(engine)?
        .into_iter()
        .find(|(object_name, _)| object_name == name)
        .map(|(_, handle)| handle)
        .ok_or_else(|| {
            CommandError::new(
                ErrorCode::NotFound,
                format!("{} object '{name}' not found", role.title),
            )
            .with_hint("Run scene.inspect to list object names.")
        })?;
    let kind = scene::object_type(engine, object)?;
    if kind != "MESH" {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            format!(
                "{} object '{name}' is a {kind} object, not a mesh",
                role.title
            ),
        )
        .with_hint("Pass a mesh object name for low, high and cage."));
    }
    let mesh = engine
        .evaluated_mesh_named(name)
        .map_err(|error| failed(role, name, error))?;
    let world = if collapsed(engine, object)? {
        Mat4::ZERO
    } else {
        xform::to_glam(scene::world_matrix(engine, object)?).as_mat4()
    };
    Ok((object, mesh, world))
}

/// The transform taking a source object's local coordinates into low object space and its
/// inverse-transpose normal matrix.
fn to_low_space(
    low_world: Mat4,
    source_world: Mat4,
    role: &str,
    name: &str,
    low_name: &str,
) -> Result<(Mat4, Mat4)> {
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

/// The authored face corner behind each evaluated triangle corner. The evaluated graph
/// triangulates face by face in face order, so the mapping exists exactly when the evaluated
/// mesh kept the authored vertex count and every triangle lies inside the face at its place.
fn authored_corners(authored: &Mesh, evaluated: &EvaluatedMesh) -> Option<Vec<[usize; 3]>> {
    if authored.positions.len() != evaluated.positions.len() {
        return None;
    }
    let mut corners = Vec::with_capacity(evaluated.triangles.len());
    let mut triangles = evaluated.triangles.iter();
    for face in 0..authored.face_count() {
        let start = usize::try_from(*authored.face_offsets.get(face)?).ok()?;
        let verts = authored.face_verts(face)?;
        for _ in 0..verts.len().checked_sub(2)? {
            let triangle = triangles.next()?;
            let mut mapped = [0usize; 3];
            for (slot, &vertex) in mapped.iter_mut().zip(triangle) {
                let vertex = i32::try_from(vertex).ok()?;
                *slot = start + verts.iter().position(|&candidate| candidate == vertex)?;
            }
            corners.push(mapped);
        }
    }
    triangles.next().is_none().then_some(corners)
}

/// The attributes of `object`'s authored mesh that apply to its evaluated mesh.
fn authored(engine: &NativeEngine, object: Handle, evaluated: &EvaluatedMesh) -> Authored {
    let Ok(mesh) = engine.mesh_read(object) else {
        return Authored::default();
    };
    let names = engine
        .value(object)
        .ok()
        .and_then(|value| value.follow("data"))
        .map(|data| {
            [
                data.string("active_uv_map_attribute").to_owned(),
                data.string("default_uv_map_attribute").to_owned(),
                data.string("active_color_attribute").to_owned(),
            ]
        })
        .unwrap_or_default();
    attributes(&mesh, &names, evaluated)
}

/// What `mesh` adds to `evaluated`, given the names of its active UV map, the UV map renders
/// use and its active colour attribute.
fn attributes(mesh: &Mesh, names: &[String; 3], evaluated: &EvaluatedMesh) -> Authored {
    let [active_uv, render_uv, active_color] = names;
    let corners = authored_corners(mesh, evaluated);
    // The evaluated mesh carries the active map, else "UVMap", else the first one.
    let carried = mesh
        .uv_maps
        .iter()
        .find(|layer| !active_uv.is_empty() && layer.name == *active_uv)
        .or_else(|| mesh.uv_maps.iter().find(|layer| layer.name == "UVMap"))
        .or_else(|| mesh.uv_maps.first())
        .map(|layer| layer.name.as_str());
    let render_uvs = mesh
        .uv_map(render_uv)
        .filter(|layer| Some(layer.name.as_str()) != carried)
        .filter(|layer| layer.values.len() == mesh.corner_verts.len())
        .map(|layer| layer.values.clone());
    let mut colors = mesh
        .colors
        .iter()
        .filter(|layer| matches!(layer.domain, MeshDomain::Point | MeshDomain::Corner));
    let color = colors
        .clone()
        .find(|layer| !active_color.is_empty() && layer.name == *active_color)
        .or_else(|| colors.next())
        .map(|layer| ColorLayer {
            point: layer.domain == MeshDomain::Point,
            values: layer.values.clone(),
        })
        .filter(|layer| {
            layer.values.len()
                == if layer.point {
                    mesh.positions.len()
                } else {
                    mesh.corner_verts.len()
                }
        });
    Authored {
        has_uv_map: !mesh.uv_maps.is_empty(),
        corners,
        render_uvs,
        color,
    }
}

fn read_mesh(
    mesh: &EvaluatedMesh,
    authored: &Authored,
    transform: Option<(Mat4, Mat4)>,
    want_uv: bool,
) -> std::result::Result<Extracted, String> {
    let vertex_count = mesh.positions.len();
    let triangle_count = mesh.triangles.len();
    let corner_count = triangle_count * 3;
    if mesh
        .triangles
        .iter()
        .flatten()
        .any(|&index| index as usize >= vertex_count)
    {
        return Err("triangle corner is outside the vertex array".into());
    }
    let expected_normals = if mesh.corner_normals {
        corner_count
    } else {
        vertex_count
    };
    if mesh.normals.len() != expected_normals {
        return Err(format!(
            "normals have {} values for {expected_normals} {}",
            mesh.normals.len(),
            if mesh.corner_normals {
                "triangle corners"
            } else {
                "vertices"
            }
        ));
    }

    let render_uvs = authored
        .render_uvs
        .as_deref()
        .zip(authored.corners.as_ref());
    if want_uv && render_uvs.is_none() {
        if mesh.uvs.is_empty() && (corner_count != 0 || !authored.has_uv_map) {
            return Err("the mesh has no UV map".into());
        }
        if mesh.uvs.len() != corner_count {
            return Err(format!(
                "the UV map has {} values for {corner_count} triangle corners",
                mesh.uvs.len()
            ));
        }
    }

    let colors = authored.color.as_ref().zip(authored.corners.as_ref());

    if mesh.tri_material.len() != triangle_count {
        return Err(format!(
            "triangles have {} material indices for {triangle_count} triangles",
            mesh.tri_material.len()
        ));
    }

    let mut triangles = Vec::with_capacity(triangle_count);
    for (triangle_index, (vertices, &material)) in
        mesh.triangles.iter().zip(&mesh.tri_material).enumerate()
    {
        let base = triangle_index * 3;
        let corner = |offset: usize| -> Corner {
            let vertex_index = vertices[offset] as usize;
            let position = Vec3::from_array(mesh.positions[vertex_index]);
            let normal = Vec3::from_array(if mesh.corner_normals {
                mesh.normals[base + offset]
            } else {
                mesh.normals[vertex_index]
            });
            let (position, normal) = match transform {
                Some((to_low, normals)) => (
                    to_low.transform_point3(position).to_array(),
                    unit(normals.transform_vector3(normal)),
                ),
                None => (position.to_array(), unit(normal)),
            };
            let uv = match render_uvs {
                _ if !want_uv => [0., 0.],
                Some((uvs, corners)) => uvs[corners[triangle_index][offset]],
                None => mesh.uvs[base + offset],
            };
            let color = match colors {
                Some((layer, corners)) => {
                    let [r, g, b, _] = layer.values[if layer.point {
                        vertex_index
                    } else {
                        corners[triangle_index][offset]
                    }];
                    [r, g, b]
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
            material,
        });
    }
    Ok(Extracted {
        triangles,
        topology: mesh.triangles.clone(),
    })
}

fn cyclic_rotation(low: [u32; 3], cage: [u32; 3]) -> Option<usize> {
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
    let mut buckets: HashMap<[u32; 3], Vec<usize>> = HashMap::new();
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

/// The low mesh, and the high and cage meshes in low object space, as the baker takes them.
pub(super) fn geometry(
    engine: &NativeEngine,
    low: &str,
    high: Option<&str>,
    cage: Option<&str>,
) -> Result<Geometry> {
    let (low_object, low_mesh, low_world) = source(engine, LOW, low)?;
    let low_geometry = read_mesh(
        &low_mesh,
        &authored(engine, low_object, &low_mesh),
        None,
        true,
    )
    .map_err(|error| failed(LOW, low, error))?;
    if low_geometry.triangles.is_empty() {
        return Err(CommandError::new(
            ErrorCode::ValidationError,
            format!("Low object '{low}' has no faces to bake"),
        )
        .with_hint("Give the low mesh at least one face and a UV map."));
    }

    let high_geometry = match high {
        Some(name) => {
            let (object, mesh, world) = source(engine, HIGH, name)?;
            let transform = to_low_space(low_world, world, HIGH.lower, name, low)?;
            let extracted = read_mesh(
                &mesh,
                &authored(engine, object, &mesh),
                Some(transform),
                false,
            )
            .map_err(|error| failed(HIGH, name, error))?;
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
            let (object, mesh, world) = source(engine, CAGE, name)?;
            let transform = to_low_space(low_world, world, CAGE.lower, name, low)?;
            let extracted = read_mesh(
                &mesh,
                &authored(engine, object, &mesh),
                Some(transform),
                false,
            )
            .map_err(|error| failed(CAGE, name, error))?;
            Some(match_cage(&low_geometry, extracted, low, name)?)
        }
        None => None,
    };

    Ok((low_geometry.triangles, high_geometry, cage_geometry))
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::testing;
    use super::*;
    use ba_blend::mesh::{ColorAttribute, Float2Attribute};
    use ba_core::dom::Kind;

    /// The corners of a square of half-size `half` in the XY plane at height `z`.
    pub(in super::super) fn flat(half: f32, z: f32) -> [[f32; 3]; 4] {
        [
            [-half, -half, z],
            [half, -half, z],
            [half, half, z],
            [-half, half, z],
        ]
    }

    /// The mesh object `name`: one smooth quad over `corners`, with the unit UV square on it
    /// when `uvs`.
    pub(in super::super) fn quad(
        engine: &mut NativeEngine,
        name: &str,
        corners: [[f32; 3]; 4],
        uvs: bool,
    ) {
        scene::upload_triangles(engine, name, &corners, &[[0, 1, 2], [0, 2, 3]], true).unwrap();
        let object = scene::object(engine, name).unwrap();
        let mut geometry = engine.mesh_geometry(object).unwrap();
        geometry.edges.clear();
        geometry.face_offsets = vec![0, 4];
        geometry.corner_verts = vec![0, 1, 2, 3];
        geometry.uvs = if uvs {
            vec![[0., 0.], [1., 0.], [1., 1.], [0., 1.]]
        } else {
            Vec::new()
        };
        geometry.material_indices.clear();
        geometry.sharp_face.clear();
        geometry.sharp_edge.clear();
        engine.mesh_replace(object, &geometry).unwrap();
    }

    pub(in super::super) fn set(
        engine: &mut NativeEngine,
        name: &str,
        path: &str,
        value: [f32; 3],
    ) {
        let object = scene::object(engine, name).unwrap();
        engine.set_vec(object, path, &value).unwrap();
    }

    fn close(a: [f32; 3], b: [f32; 3]) -> bool {
        a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-5)
    }

    fn extracted(topology: &[[u32; 3]]) -> Extracted {
        Extracted {
            triangles: topology
                .iter()
                .map(|corners| Triangle {
                    corners: corners.map(|vertex| Corner {
                        position: [vertex as f32, 0., 0.],
                        ..Default::default()
                    }),
                    material: 0,
                })
                .collect(),
            topology: topology.to_vec(),
        }
    }

    #[test]
    fn low_mesh_is_read_per_triangle_corner_in_object_space() {
        let mut engine = testing::factory();
        quad(&mut engine, "Low", flat(1., 0.), true);
        set(&mut engine, "Low", "location", [3., 4., 5.]);
        let (low, high, cage) = geometry(&engine, "Low", None, None).unwrap();
        assert!(high.is_none() && cage.is_none());
        assert_eq!(low.len(), 2);
        let positions: Vec<[f32; 3]> = low
            .iter()
            .flat_map(|triangle| triangle.corners.map(|corner| corner.position))
            .collect();
        let corners = flat(1., 0.);
        assert_eq!(
            positions,
            [0, 1, 2, 0, 2, 3].map(|vertex: usize| corners[vertex])
        );
        let uvs: Vec<[f32; 2]> = low
            .iter()
            .flat_map(|triangle| triangle.corners.map(|corner| corner.uv))
            .collect();
        assert_eq!(
            uvs,
            [[0., 0.], [1., 0.], [1., 1.], [0., 0.], [1., 1.], [0., 1.]]
        );
        for corner in low.iter().flat_map(|triangle| triangle.corners) {
            assert!(close(corner.normal, [0., 0., 1.]), "{corner:?}");
            assert_eq!(corner.color, [1., 1., 1.]);
        }
        assert!(low.iter().all(|triangle| triangle.material == 0));
    }

    #[test]
    fn high_and_cage_are_transformed_into_low_object_space() {
        let mut engine = testing::factory();
        quad(&mut engine, "Low", flat(1., 0.), true);
        set(&mut engine, "Low", "location", [0., 0., 1.]);
        set(&mut engine, "Low", "scale", [2., 2., 2.]);
        // z = 0.5 x in object space, z = 1.5 x in the world after the object's scale.
        quad(
            &mut engine,
            "High",
            [[-4., -4., -2.], [4., -4., 2.], [4., 4., 2.], [-4., 4., -2.]],
            false,
        );
        set(&mut engine, "High", "location", [0., 0., 1.1]);
        set(&mut engine, "High", "scale", [1., 1., 3.]);
        quad(&mut engine, "Cage", flat(1., 0.25), false);
        set(&mut engine, "Cage", "location", [0., 0., 1.]);
        set(&mut engine, "Cage", "scale", [2., 2., 2.]);
        let (low, high, cage) = geometry(&engine, "Low", Some("High"), Some("Cage")).unwrap();
        let high = high.unwrap();
        assert_eq!(high.len(), 2);
        // World (-4, -4, 1.1 - 6) in a frame at z = 1 scaled by 2.
        assert!(close(high[0].corners[0].position, [-2., -2., -2.95]));
        assert!(close(high[0].corners[1].position, [2., -2., 3.05]));
        let expected = Vec3::new(-1.5, 0., 1.).normalize().to_array();
        for corner in high.iter().flat_map(|triangle| triangle.corners) {
            assert!(close(corner.normal, expected), "{corner:?}");
            assert_eq!(corner.uv, [0., 0.]);
        }
        let cage = cage.unwrap();
        assert_eq!(cage.len(), low.len());
        for (cage, low) in cage.iter().zip(&low) {
            for (cage, low) in cage.corners.iter().zip(low.corners) {
                let [x, y, _] = low.position;
                assert!(close(cage.position, [x, y, 0.25]), "{cage:?}");
            }
        }
    }

    #[test]
    fn sources_are_checked_by_role() {
        let mut engine = testing::factory();
        quad(&mut engine, "Low", flat(1., 0.), true);
        quad(&mut engine, "Bare", flat(1., 0.), false);
        engine
            .mesh_upload("Points", &[0., 0., 0., 1., 0., 0.], &[], &[], false)
            .unwrap();

        let error = geometry(&engine, "Nope", None, None).unwrap_err();
        assert_eq!(error.code, ErrorCode::NotFound);
        assert_eq!(error.message, "Low object 'Nope' not found");
        assert_eq!(
            error.fix_hint.as_deref(),
            Some("Run scene.inspect to list object names.")
        );
        let error = geometry(&engine, "Low", Some("Nope"), None).unwrap_err();
        assert_eq!(error.message, "High object 'Nope' not found");
        let error = geometry(&engine, "Low", None, Some("Nope")).unwrap_err();
        assert_eq!(error.message, "Cage object 'Nope' not found");

        let error = geometry(&engine, "Camera", None, None).unwrap_err();
        assert_eq!(error.code, ErrorCode::InvalidState);
        assert_eq!(
            error.message,
            "Low object 'Camera' is a CAMERA object, not a mesh"
        );
        assert_eq!(
            error.fix_hint.as_deref(),
            Some("Pass a mesh object name for low, high and cage.")
        );
        let error = geometry(&engine, "Low", Some("Light"), None).unwrap_err();
        assert_eq!(
            error.message,
            "High object 'Light' is a LIGHT object, not a mesh"
        );

        for name in ["Bare", "Points"] {
            let error = geometry(&engine, name, None, None).unwrap_err();
            assert_eq!(error.code, ErrorCode::BlenderError);
            assert_eq!(
                error.message,
                format!("Reading low mesh '{name}': the mesh has no UV map")
            );
        }
        let error = geometry(&engine, "Low", Some("Points"), None).unwrap_err();
        assert_eq!(error.code, ErrorCode::ValidationError);
        assert_eq!(
            error.message,
            "High object 'Points' has no faces to bake from"
        );
        assert_eq!(
            error.fix_hint.as_deref(),
            Some("Give the high mesh at least one face.")
        );
    }

    #[test]
    fn a_faceless_low_mesh_with_a_uv_map_has_nothing_to_bake() {
        let mut engine = testing::factory();
        engine
            .mesh_upload("Points", &[0., 0., 0., 1., 0., 0.], &[], &[], false)
            .unwrap();
        let mesh = scene::evaluated_mesh(&engine, "Points").unwrap();
        let with_map = Authored {
            has_uv_map: true,
            ..Default::default()
        };
        assert!(
            read_mesh(&mesh, &with_map, None, true)
                .unwrap()
                .triangles
                .is_empty()
        );
        assert_eq!(
            read_mesh(&mesh, &Authored::default(), None, true).unwrap_err(),
            "the mesh has no UV map"
        );
    }

    #[test]
    fn singular_transforms_are_refused() {
        let mut engine = testing::factory();
        quad(&mut engine, "Low", flat(1., 0.), true);
        quad(&mut engine, "High", flat(2., 0.05), false);
        set(&mut engine, "High", "scale", [1., 0., 1.]);
        let error = geometry(&engine, "Low", Some("High"), None).unwrap_err();
        assert_eq!(error.code, ErrorCode::ValidationError);
        assert_eq!(
            error.message,
            "high object 'High' has a singular transform relative to the low object; cannot transform its normals"
        );
        assert_eq!(
            error.fix_hint.as_deref(),
            Some("Give the high and cage meshes non-zero, invertible object transforms.")
        );
        set(&mut engine, "High", "scale", [1., 1., 1.]);
        set(&mut engine, "Low", "scale", [0., 0., 0.]);
        let error = geometry(&engine, "Low", None, Some("High")).unwrap_err();
        assert_eq!(error.code, ErrorCode::ValidationError);
        assert_eq!(
            error.message,
            "Low object 'Low' has a singular transform; cannot transform cage object 'High' into its object space"
        );
        assert_eq!(
            error.fix_hint.as_deref(),
            Some("Give the low mesh a non-zero, invertible object transform.")
        );
        // A zero scale only matters when another mesh has to be placed in low space.
        assert!(geometry(&engine, "Low", None, None).is_ok());

        let skew = Mat4::from_cols_array(&[
            1., 0., 0., 0., 2., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
        ]);
        assert!(to_low_space(Mat4::IDENTITY, skew, "high", "H", "L").is_err());
        let mut infinite = Mat4::IDENTITY;
        infinite.w_axis.x = f32::INFINITY;
        assert!(to_low_space(infinite, Mat4::IDENTITY, "high", "H", "L").is_err());
        let (transform, normals) = to_low_space(
            Mat4::from_translation(Vec3::new(1., 2., 3.)),
            Mat4::from_scale(Vec3::new(1., 1., 4.)),
            "high",
            "H",
            "L",
        )
        .unwrap();
        assert_eq!(
            transform.transform_point3(Vec3::ONE).to_array(),
            [0., -1., 1.]
        );
        assert_eq!(
            normals.transform_vector3(Vec3::Z).to_array(),
            [0., 0., 0.25]
        );
    }

    #[test]
    fn a_cage_is_matched_to_the_low_triangle_order() {
        let low = extracted(&[[0, 1, 2], [0, 2, 3]]);
        let matched = match_cage(&low, extracted(&[[3, 0, 2], [1, 2, 0]]), "L", "C").unwrap();
        let order: Vec<[f32; 3]> = matched
            .iter()
            .map(|triangle| triangle.corners.map(|corner| corner.position[0]))
            .collect();
        assert_eq!(order, [[0., 1., 2.], [0., 2., 3.]]);
        assert_eq!(cyclic_rotation([0, 1, 2], [2, 0, 1]), Some(1));
        assert_eq!(cyclic_rotation([0, 1, 2], [0, 2, 1]), None);

        let error = match_cage(&low, extracted(&[[0, 1, 2]]), "L", "C").unwrap_err();
        assert_eq!(error.code, ErrorCode::ValidationError);
        assert_eq!(
            error.message,
            "Cage object 'C' does not match low object 'L': it has 1 triangles but the low mesh has 2"
        );
        assert_eq!(
            error.fix_hint.as_deref(),
            Some(
                "Use an explicit cage object with the same vertices, faces and triangle corners as the low mesh."
            )
        );
        let error = match_cage(&low, extracted(&[[0, 1, 2], [0, 2, 4]]), "L", "C").unwrap_err();
        assert_eq!(
            error.message,
            "Cage object 'C' does not match low object 'L': no cage triangle matches low triangle 1"
        );
        let error = match_cage(&low, extracted(&[[0, 2, 1], [0, 2, 3]]), "L", "C").unwrap_err();
        assert_eq!(
            error.message,
            "Cage object 'C' does not match low object 'L': low triangle 0 has reversed or mismatched corner order in the cage"
        );
        // Two low triangles on the same vertices each take their own cage triangle.
        let twins = extracted(&[[0, 1, 2], [0, 1, 2]]);
        assert!(match_cage(&twins, extracted(&[[1, 2, 0], [2, 0, 1]]), "L", "C").is_ok());
        assert!(match_cage(&twins, extracted(&[[1, 2, 0], [0, 2, 1]]), "L", "C").is_err());
    }

    #[test]
    fn a_cage_with_other_triangles_is_refused_through_the_scene() {
        let mut engine = testing::factory();
        quad(&mut engine, "Low", flat(1., 0.), true);
        let error = geometry(&engine, "Low", None, Some("Cube")).unwrap_err();
        assert_eq!(error.code, ErrorCode::ValidationError);
        assert_eq!(
            error.message,
            "Cage object 'Cube' does not match low object 'Low': it has 12 triangles but the low mesh has 2"
        );
        let corners = flat(1., 0.1);
        scene::upload_triangles(
            &mut engine,
            "Flipped",
            &corners,
            &[[0, 2, 1], [0, 3, 2]],
            true,
        )
        .unwrap();
        let error = geometry(&engine, "Low", None, Some("Flipped")).unwrap_err();
        assert!(
            error
                .message
                .ends_with("low triangle 0 has reversed or mismatched corner order in the cage"),
            "{}",
            error.message
        );
    }

    #[test]
    fn authored_colours_and_render_uvs_follow_the_evaluated_corners() {
        let mut engine = testing::factory();
        quad(&mut engine, "Low", flat(1., 0.), true);
        let object = scene::object(&engine, "Low").unwrap();
        let evaluated = scene::evaluated_mesh(&engine, "Low").unwrap();
        let mut mesh = engine.mesh_read(object).unwrap();
        assert_eq!(
            authored_corners(&mesh, &evaluated),
            Some(vec![[0, 1, 2], [0, 2, 3]])
        );
        let shade = |index: usize| [index as f32 * 0.25, 0.5, 1. - index as f32 * 0.25, 1.];
        mesh.colors = vec![
            ColorAttribute {
                name: "Face".into(),
                domain: MeshDomain::Face,
                values: vec![[0.; 4]],
            },
            ColorAttribute {
                name: "Paint".into(),
                domain: MeshDomain::Corner,
                values: (0..4).map(shade).collect(),
            },
            ColorAttribute {
                name: "Points".into(),
                domain: MeshDomain::Point,
                values: (0..4).rev().map(shade).collect(),
            },
        ];
        let names = |color: &str, render_uv: &str| {
            [
                "UVMap".to_string(),
                render_uv.to_string(),
                color.to_string(),
            ]
        };
        let colors = |authored: &Authored| -> Vec<[f32; 3]> {
            read_mesh(&evaluated, authored, None, true)
                .unwrap()
                .triangles
                .iter()
                .flat_map(|triangle| triangle.corners.map(|corner| corner.color))
                .collect()
        };
        let rgb = |index: usize| {
            let [r, g, b, _] = shade(index);
            [r, g, b]
        };
        // No active attribute: the first point or corner colour layer.
        let first = attributes(&mesh, &names("", "UVMap"), &evaluated);
        assert_eq!(colors(&first), [0, 1, 2, 0, 2, 3].map(rgb));
        let points = attributes(&mesh, &names("Points", "UVMap"), &evaluated);
        assert_eq!(colors(&points), [3, 2, 1, 3, 1, 0].map(rgb));
        assert!(first.render_uvs.is_none());

        mesh.uv_maps.push(Float2Attribute {
            name: "Lightmap".into(),
            domain: MeshDomain::Corner,
            values: vec![[0.5, 0.5], [0.75, 0.5], [0.75, 0.75], [0.5, 0.75]].into(),
        });
        let render = attributes(&mesh, &names("", "Lightmap"), &evaluated);
        let uvs: Vec<[f32; 2]> = read_mesh(&evaluated, &render, None, true)
            .unwrap()
            .triangles
            .iter()
            .flat_map(|triangle| triangle.corners.map(|corner| corner.uv))
            .collect();
        assert_eq!(
            uvs,
            [
                [0.5, 0.5],
                [0.75, 0.5],
                [0.75, 0.75],
                [0.5, 0.5],
                [0.75, 0.75],
                [0.5, 0.75]
            ]
        );

        // An evaluated mesh with other vertices or faces keeps its own UVs and bakes white.
        let cube = scene::evaluated_mesh(&engine, "Cube").unwrap();
        assert_eq!(authored_corners(&mesh, &cube), None);
        let other = attributes(&mesh, &names("Paint", "Lightmap"), &cube);
        let read = read_mesh(&cube, &other, None, true).unwrap();
        assert!(
            read.triangles
                .iter()
                .flat_map(|triangle| triangle.corners)
                .all(|corner| corner.color == [1., 1., 1.])
        );
        assert_eq!(read.triangles[0].corners[1].uv, cube.uvs[1]);
        assert!(engine.find(Kind::Object, "Low").is_ok());
    }
}
