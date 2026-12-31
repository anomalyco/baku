//! Creating and replacing mesh objects in the document.

use super::super::support::{invalid_state, not_found, shim};
use super::capture;
use super::math::V3;
use ba_core::dom::{Kind, NativeEngine};
use ba_core::engine_abi::CommandError;
use serde_json::json;

pub use ba_core::dom::Handle;
pub use ba_core::dom::mesh::MeshGeometry;

/// Polygon geometry from positions and faces (vertex indices, counter-clockwise seen from
/// outside). Faces are flat shaded; edges are derived when the geometry is written. Nothing is
/// checked here: writing rejects short faces and indices outside `positions`.
pub fn from_polygons(positions: &[[f32; 3]], faces: &[Vec<u32>]) -> MeshGeometry {
    let mut face_offsets = Vec::with_capacity(faces.len() + 1);
    let mut corner_verts = Vec::with_capacity(faces.iter().map(Vec::len).sum());
    if !faces.is_empty() {
        face_offsets.push(0);
    }
    for face in faces {
        corner_verts.extend(face.iter().map(|&v| i32::try_from(v).unwrap_or(-1)));
        face_offsets.push(i32::try_from(corner_verts.len()).unwrap_or(-1));
    }
    MeshGeometry {
        positions: positions.to_vec(),
        face_offsets,
        corner_verts,
        sharp_face: vec![true; faces.len()],
        ..MeshGeometry::default()
    }
}

/// Triangle geometry from positions and index triples; see [`from_polygons`].
pub fn from_triangles(positions: &[[f32; 3]], triangles: &[[u32; 3]]) -> MeshGeometry {
    let faces: Vec<Vec<u32>> = triangles.iter().map(|t| t.to_vec()).collect();
    from_polygons(positions, &faces)
}

/// The faces of `geometry` as vertex index lists, in face order.
pub fn polygons(geometry: &MeshGeometry) -> Vec<Vec<u32>> {
    geometry
        .face_offsets
        .windows(2)
        .map(|span| {
            let (start, end) = (span[0].max(0) as usize, span[1].max(0) as usize);
            geometry
                .corner_verts
                .get(start..end)
                .unwrap_or_default()
                .iter()
                .map(|&v| v.max(0) as u32)
                .collect()
        })
        .collect()
}

/// An axis-aligned cube centred on the origin with edge `2 * half`: 8 vertices and 6 quads
/// wound outwards.
pub fn cube(half: f32) -> MeshGeometry {
    let h = half;
    let positions = [
        [-h, -h, -h],
        [-h, -h, h],
        [-h, h, -h],
        [-h, h, h],
        [h, -h, -h],
        [h, -h, h],
        [h, h, -h],
        [h, h, h],
    ];
    let faces = [
        vec![0, 1, 3, 2],
        vec![2, 3, 7, 6],
        vec![6, 7, 5, 4],
        vec![4, 5, 1, 0],
        vec![2, 6, 4, 0],
        vec![7, 3, 1, 5],
    ];
    from_polygons(&positions, &faces)
}

/// A closed UV sphere around the origin, poles on Z: `segments` meridians (at least 3) and
/// `rings` latitude bands (at least 2), triangle fans at the poles and quads between, wound
/// outwards. It has `segments * (rings - 1) + 2` vertices.
pub fn uv_sphere(radius: f32, segments: u32, rings: u32) -> MeshGeometry {
    let (segments, rings) = (segments.max(3), rings.max(2));
    let radius = f64::from(radius);
    let mut positions = Vec::with_capacity((segments * (rings - 1) + 2) as usize);
    for ring in 1..rings {
        let polar = std::f64::consts::PI * f64::from(ring) / f64::from(rings);
        for segment in 0..segments {
            let azimuth = std::f64::consts::TAU * f64::from(segment) / f64::from(segments);
            positions.push([
                (radius * polar.sin() * azimuth.cos()) as f32,
                (radius * polar.sin() * azimuth.sin()) as f32,
                (radius * polar.cos()) as f32,
            ]);
        }
    }
    let top = positions.len() as u32;
    positions.push([0.0, 0.0, radius as f32]);
    let bottom = top + 1;
    positions.push([0.0, 0.0, -radius as f32]);
    let at = |ring: u32, segment: u32| (ring - 1) * segments + segment % segments;
    let mut faces = Vec::with_capacity((segments * rings) as usize);
    for segment in 0..segments {
        faces.push(vec![top, at(1, segment), at(1, segment + 1)]);
        for ring in 1..rings - 1 {
            faces.push(vec![
                at(ring, segment),
                at(ring + 1, segment),
                at(ring + 1, segment + 1),
                at(ring, segment + 1),
            ]);
        }
        faces.push(vec![
            bottom,
            at(rings - 1, segment + 1),
            at(rings - 1, segment),
        ]);
    }
    from_polygons(&positions, &faces)
}

/// The object `name` stands for, or `NotFound`. When several objects share the name it is
/// the one the engine evaluates: an object of the active scene first, then a local one, then
/// the first in the file.
pub fn object_handle(engine: &NativeEngine, name: &str) -> Result<Handle, CommandError> {
    let missing = || {
        not_found(format!("Object '{name}' not found"))
            .with_hint("Run scene.inspect to list object names.")
    };
    // The engine's own choice is local first; it differs only among namesakes.
    let found = engine.find(Kind::Object, name).map_err(|_| missing())?;
    match capture::named_object(engine, name) {
        Some(object) if object != found.old() => engine
            .items(Kind::Object)
            .into_iter()
            .find(|handle| handle.old() == object)
            .ok_or_else(missing),
        _ => Ok(found),
    }
}

/// The mesh datablock of the object named `object_name`: `NotFound` for an unknown object,
/// `InvalidState` when the object is not a mesh.
pub fn mesh_handle(engine: &NativeEngine, object_name: &str) -> Result<Handle, CommandError> {
    let object = object_handle(engine, object_name)?;
    let kind = engine
        .get_json(object, "type")
        .ok()
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_default();
    let mesh = match engine.ptr(object, "data") {
        Ok(Some(data)) if kind == "MESH" && engine.kind(data).ok() == Some(Kind::Mesh) => data,
        _ => {
            return Err(invalid_state(format!(
                "Object '{object_name}' is a {kind} object, not a mesh"
            ))
            .with_hint("Use a mesh object, or build geometry from ba run / program.run.")
            .with_details(json!({"object": object_name, "type": kind})));
        }
    };
    Ok(mesh)
}

/// The authored (base) mesh of an object, before modifiers.
pub fn read_mesh(engine: &NativeEngine, object_name: &str) -> Result<MeshGeometry, CommandError> {
    let mesh = mesh_handle(engine, object_name)?;
    engine.mesh_geometry(mesh).map_err(shim)
}

/// Replaces the geometry of an object's mesh datablock (every object using that datablock
/// changes), keeping its material slots. The document is unchanged when this fails.
pub fn replace_mesh(
    engine: &mut NativeEngine,
    object_name: &str,
    geometry: &MeshGeometry,
) -> Result<(), CommandError> {
    let mesh = mesh_handle(engine, object_name)?;
    engine.mesh_replace(mesh, geometry).map_err(shim)
}

/// Creates a mesh datablock and an object using it, linked into the active scene's collection
/// so that it is evaluated and visible, optionally at `location`. Returns the object's name,
/// which differs from `name` when that was taken. The document is unchanged when this fails.
pub fn create_mesh_object(
    engine: &mut NativeEngine,
    name: &str,
    geometry: &MeshGeometry,
    location: Option<V3>,
) -> Result<String, CommandError> {
    engine
        .transaction(|staged| {
            let mesh = staged.create(Kind::Mesh, name)?;
            let object = staged.create_object(name, Some(mesh))?;
            staged.mesh_replace(mesh, geometry)?;
            if let Some(location) = location {
                staged.set_json(object, "location", json!(location))?;
            }
            Ok(staged.value(object)?.id_name().to_owned())
        })
        .map_err(shim)
}

/// Sets an object's location.
pub fn set_location(
    engine: &mut NativeEngine,
    object_name: &str,
    location: V3,
) -> Result<(), CommandError> {
    set_transform(engine, object_name, Some(location), None, None)
}

/// Sets the given parts of an object's local transform: location, XYZ Euler rotation in
/// radians and scale. A rotation also makes XYZ Euler the object's rotation mode, whatever
/// it was: in another mode the Euler angles would be ignored or read in another axis order.
/// The document is unchanged when this fails.
pub fn set_transform(
    engine: &mut NativeEngine,
    object_name: &str,
    location: Option<V3>,
    rotation_euler: Option<V3>,
    scale: Option<V3>,
) -> Result<(), CommandError> {
    let object = object_handle(engine, object_name)?;
    engine
        .transaction(|staged| {
            if rotation_euler.is_some() {
                staged.set_json(object, "rotation_mode", json!("XYZ"))?;
            }
            for (path, value) in [
                ("location", location),
                ("rotation_euler", rotation_euler),
                ("scale", scale),
            ] {
                if let Some(value) = value {
                    staged.set_json(object, path, json!(value))?;
                }
            }
            Ok(())
        })
        .map_err(shim)
}

#[cfg(test)]
mod tests {
    use super::super::capture;
    use super::*;
    use crate::native_core_ops::testkit::Harness;
    use ba_core::engine_abi::ErrorCode;

    #[test]
    fn created_mesh_reads_back() {
        let mut h = Harness::empty();
        let geometry = cube(0.5);
        let name = create_mesh_object(&mut h.engine, "Box", &geometry, None).unwrap();
        assert_eq!(name, "Box");
        let read = read_mesh(&h.engine, "Box").unwrap();
        assert_eq!(read.positions, geometry.positions);
        assert_eq!(polygons(&read), polygons(&geometry));
        assert_eq!(read.edges.len(), 12);
        assert_eq!(polygons(&read).len(), 6);

        // A taken name is made unique, as Blender does.
        let second = create_mesh_object(&mut h.engine, "Box", &uv_sphere(1.0, 8, 4), None).unwrap();
        assert_eq!(second, "Box.001");
        let sphere = read_mesh(&h.engine, &second).unwrap();
        assert_eq!(sphere.positions.len(), 8 * 3 + 2);
        assert_eq!(polygons(&sphere).len(), 8 * 4);
        assert_eq!(read_mesh(&h.engine, "Box").unwrap().positions.len(), 8);
    }

    #[test]
    fn generators_are_closed_and_outward() {
        for geometry in [cube(1.0), uv_sphere(1.0, 12, 6), uv_sphere(2.0, 3, 2)] {
            let faces = polygons(&geometry);
            let mut edges = std::collections::HashMap::new();
            let mut volume = 0.0;
            for face in &faces {
                for (i, &a) in face.iter().enumerate() {
                    let b = face[(i + 1) % face.len()];
                    assert!(edges.insert((a, b), ()).is_none(), "repeated directed edge");
                }
                let p = |v: u32| super::super::math::v3(geometry.positions[v as usize]);
                for pair in face[1..].windows(2) {
                    let (a, b, c) = (p(face[0]), p(pair[0]), p(pair[1]));
                    volume += super::super::math::dot(a, super::super::math::cross(b, c)) / 6.0;
                }
            }
            assert!(
                edges.keys().all(|&(a, b)| edges.contains_key(&(b, a))),
                "open edge"
            );
            assert!(volume > 0.0, "inward winding: {volume}");
        }
        assert_eq!(polygons(&cube(1.0)).len(), 6);
    }

    #[test]
    fn replacing_a_mesh_changes_the_evaluated_surface() {
        let mut h = Harness::factory();
        assert_eq!(
            capture::surface(&h.engine, "Cube").unwrap().triangles.len(),
            12
        );
        replace_mesh(&mut h.engine, "Cube", &uv_sphere(2.0, 16, 8)).unwrap();
        let surface = capture::surface(&h.engine, "Cube").unwrap();
        assert_eq!(surface.triangles.len(), 16 * 2 + 16 * 6 * 2);
        let (min, max) = surface.aabb().unwrap();
        assert!((min[2] + 2.0).abs() < 1e-6 && (max[2] - 2.0).abs() < 1e-6);
        assert_eq!(
            read_mesh(&h.engine, "Cube").unwrap().positions.len(),
            16 * 7 + 2
        );
    }

    #[test]
    fn unknown_and_non_mesh_objects_are_refused() {
        let mut h = Harness::factory();
        for error in [
            object_handle(&h.engine, "Nope").unwrap_err(),
            mesh_handle(&h.engine, "Nope").unwrap_err(),
            read_mesh(&h.engine, "Nope").unwrap_err(),
            replace_mesh(&mut h.engine, "Nope", &cube(1.0)).unwrap_err(),
            set_location(&mut h.engine, "Nope", [0.0; 3]).unwrap_err(),
        ] {
            assert_eq!(error.code, ErrorCode::NotFound);
            assert_eq!(error.message, "Object 'Nope' not found");
        }
        let error = mesh_handle(&h.engine, "Camera").unwrap_err();
        assert_eq!(error.code, ErrorCode::InvalidState);
        assert_eq!(
            error.message,
            "Object 'Camera' is a CAMERA object, not a mesh"
        );
        assert_eq!(
            read_mesh(&h.engine, "Light").unwrap_err().code,
            ErrorCode::InvalidState
        );
    }

    #[test]
    fn a_failed_write_leaves_the_document_unchanged() {
        let mut h = Harness::factory();
        let before = h.engine.exact_save().to_vec();
        let broken = from_polygons(
            &[[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            &[vec![0, 1, 7]],
        );
        let error = create_mesh_object(&mut h.engine, "Broken", &broken, None).unwrap_err();
        assert_eq!(error.code, ErrorCode::ValidationError);
        assert_eq!(h.engine.exact_save(), before.as_slice());
        assert!(object_handle(&h.engine, "Broken").is_err());

        let error = create_mesh_object(&mut h.engine, "Bad\0Name", &cube(1.0), None).unwrap_err();
        assert_eq!(error.code, ErrorCode::ValidationError);
        let short = from_polygons(&[[0.0; 3], [1.0, 0.0, 0.0]], &[vec![0, 1]]);
        assert!(replace_mesh(&mut h.engine, "Cube", &short).is_err());
        let nan = from_polygons(&[[f32::NAN; 3]; 3], &[vec![0, 1, 2]]);
        assert!(create_mesh_object(&mut h.engine, "Nan", &nan, Some([1.0; 3])).is_err());
        assert_eq!(h.engine.exact_save(), before.as_slice());
    }

    #[test]
    fn location_moves_the_object() {
        let mut h = Harness::empty();
        let name =
            create_mesh_object(&mut h.engine, "Box", &cube(1.0), Some([4.0, 0.0, 0.0])).unwrap();
        assert_eq!(
            capture::object(&h.engine, &name).unwrap().location,
            [4.0, 0.0, 0.0]
        );
        set_location(&mut h.engine, &name, [0.0, -3.0, 0.5]).unwrap();
        let surface = capture::surface(&h.engine, &name).unwrap();
        assert_eq!(
            surface.aabb().unwrap(),
            ([-1.0, -4.0, -0.5], [1.0, -2.0, 1.5])
        );
    }

    #[test]
    fn a_rotation_is_xyz_euler_whatever_the_mode_was() {
        let rotation = [0.5, 0.7, 1.1];
        let (sx, cx) = f64::sin_cos(rotation[0]);
        let (sy, cy) = f64::sin_cos(rotation[1]);
        let (sz, cz) = f64::sin_cos(rotation[2]);
        // Rz · Ry · Rx.
        let expected = [
            [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
            [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
            [-sy, cy * sx, cy * cx],
        ];
        for mode in ["XYZ", "QUATERNION", "AXIS_ANGLE", "ZYX", "YXZ"] {
            let mut h = Harness::factory();
            let cube = object_handle(&h.engine, "Cube").unwrap();
            h.engine
                .set_json(cube, "rotation_mode", json!(mode))
                .unwrap();
            set_transform(&mut h.engine, "Cube", None, Some(rotation), None).unwrap();
            let matrix = capture::object(&h.engine, "Cube").unwrap().matrix_world;
            for (r, row) in expected.iter().enumerate() {
                for (c, cell) in row.iter().enumerate() {
                    assert!(
                        (matrix[r][c] - cell).abs() < 1e-6,
                        "{mode}: [{r}][{c}] is {}, not {cell}",
                        matrix[r][c]
                    );
                }
            }
            assert_eq!(h.engine.get_json(cube, "rotation_mode").unwrap(), "XYZ");
            let surface = capture::surface(&h.engine, "Cube").unwrap();
            assert_eq!(surface.matrix_world, matrix, "{mode}");
        }

        // Without a rotation the mode is the object's own.
        let mut h = Harness::factory();
        let cube = object_handle(&h.engine, "Cube").unwrap();
        h.engine
            .set_json(cube, "rotation_mode", json!("QUATERNION"))
            .unwrap();
        set_transform(&mut h.engine, "Cube", Some([1.0; 3]), None, Some([2.0; 3])).unwrap();
        assert_eq!(
            h.engine.get_json(cube, "rotation_mode").unwrap(),
            "QUATERNION"
        );
    }
}
