//! Geometry-node and animation evaluation for the scene writer.
//!
//! These helpers let the C ABI mutate a [`ba_blend::writer::Scene`] using the
//! native GPU/CPU implementations: [`geonodes`] runs a real two-node
//! `TransformGeometry` -> `SubdivideMesh` graph, and [`animate`] samples a
//! native armature rig from .blend bytes. Both functions validate all inputs
//! before doing work and commit their result atomically, so a failed call
//! leaves the scene unchanged.
//!
//! # Supported limitations
//!
//! - `geonodes` accepts only finite affine column-major matrices. The final
//!   homogeneous row must be `[0, 0, 0, 1]` within `1e-5`.
//! - Subdivision is simple (non-smoothing) Catmull-Clark topology refinement,
//!   matching `Node::SubdivideMesh`. Levels are limited to 10 and the
//!   conservative post-subdivision vertex, face and corner-index bounds are
//!   checked before any buffer is allocated.
//! - The writer mesh must use a valid face-offset/corner topology. Explicit
//!   edges are preserved when subdivision does not change topology; when it
//!   does, edges are regenerated from the resulting faces and loose edges are
//!   dropped. Material indices are carried through both nodes.
//! - UVs are single-valued per vertex in the GPU mesh representation.
//!   Conflicting corner UVs for one vertex are rejected instead of silently
//!   dropping a UV seam; consistent corner UVs are copied back per corner.
//! - `animate` binds one local armature object by object name and the mesh
//!   objects whose enabled-agnostic local `ARMATURE` modifier targets that
//!   object. Linked libraries, external overrides and multi-armature stacks
//!   are outside this path. `ba_anim::rig` documents the supported rig,
//!   shape-key, driver, NLA and IK subsets.
//! - Local vertices and evaluated world transforms are copied back from skins. The scene
//!   mesh must have the same vertex count/order as its source skin; scene
//!   topology, edges, UVs and material slots are preserved. Meshes without a
//!   matching name in the scene are skipped, and at least one scene mesh must
//!   match the armature's skinned meshes.
use std::collections::HashSet;

use anyhow::{Context, Result, bail, ensure};
use ba_blend::writer::{Geometry, Scene};
use ba_geonodes_gpu::{
    AnimatedRig, Engine, Mat4, Mesh, Node, NodeGraph, SocketValue, Topology, Vec2, Vec3,
};
use glam::Vec4;

const MAX_VERTICES: usize = 4_000_000;
const MAX_FACES: usize = 4_000_000;
const MAX_INDICES: usize = 32_000_000;
const MAX_EDGES: usize = 32_000_000;
const MAX_SUBDIVISION_LEVELS: u32 = 10;

#[derive(Clone, Copy)]
struct GeometryInfo {
    vertices: usize,
    faces: usize,
    corners: usize,
    edges: usize,
    has_uvs: bool,
    has_materials: bool,
}

fn affine_transform(transform: [f32; 16]) -> Result<Mat4> {
    ensure!(
        transform.iter().all(|value| value.is_finite()),
        "non-finite transform"
    );
    let matrix = Mat4::from_cols_array(&transform);
    ensure!(
        matrix.is_finite() && matrix.row(3).abs_diff_eq(Vec4::W, 1e-5),
        "expected finite affine transform"
    );
    Ok(matrix)
}

fn inspect_geometry(geometry: &Geometry) -> Result<GeometryInfo> {
    let vertices = geometry.positions.len();
    let corners = geometry.corner_verts.len();
    let edges = geometry.edges.len();
    ensure!(vertices <= MAX_VERTICES, "mesh exceeds vertex work bound");
    ensure!(corners <= MAX_INDICES, "mesh exceeds corner work bound");
    ensure!(edges <= MAX_EDGES, "mesh exceeds edge work bound");
    ensure!(
        geometry
            .positions
            .iter()
            .all(|point| point.iter().all(|value| value.is_finite())),
        "non-finite vertex position"
    );

    let has_uvs = !geometry.uvs.is_empty();
    ensure!(
        !has_uvs || geometry.uvs.len() == corners,
        "uv count does not match corner count"
    );
    ensure!(
        geometry
            .uvs
            .iter()
            .all(|uv| uv.iter().all(|value| value.is_finite())),
        "non-finite uv"
    );

    let faces = if geometry.face_offsets.is_empty() {
        ensure!(corners == 0, "missing face offsets");
        0
    } else {
        ensure!(
            geometry.face_offsets.len() <= MAX_FACES + 1,
            "mesh exceeds face work bound"
        );
        ensure!(
            geometry.face_offsets.iter().all(|&offset| offset >= 0),
            "negative face offset"
        );
        let faces = geometry.face_offsets.len() - 1;
        ensure!(faces <= MAX_FACES, "mesh exceeds face work bound");
        ensure!(geometry.face_offsets[0] == 0, "invalid face offsets");
        ensure!(
            geometry.face_offsets[faces] as usize == corners,
            "invalid face offsets"
        );
        for pair in geometry.face_offsets.windows(2) {
            let start = pair[0] as usize;
            let end = pair[1] as usize;
            ensure!(end >= start && end - start >= 3, "invalid face offset span");
        }
        faces
    };

    ensure!(
        geometry
            .corner_verts
            .iter()
            .all(|&vertex| vertex >= 0 && (vertex as usize) < vertices),
        "corner vertex index out of range"
    );
    for &[a, b] in &geometry.edges {
        ensure!(
            a >= 0 && b >= 0 && (a as usize) < vertices && (b as usize) < vertices,
            "edge vertex index out of range"
        );
        ensure!(a != b, "self-loop edge");
    }

    let has_materials = !geometry.material_indices.is_empty();
    ensure!(
        !has_materials || geometry.material_indices.len() == faces,
        "material index count does not match faces"
    );
    ensure!(
        geometry
            .material_indices
            .iter()
            .all(|&material| material >= 0),
        "negative material index"
    );

    Ok(GeometryInfo {
        vertices,
        faces,
        corners,
        edges,
        has_uvs,
        has_materials,
    })
}

fn check_work_bounds(info: GeometryInfo, levels: u32) -> Result<()> {
    ensure!(
        levels <= MAX_SUBDIVISION_LEVELS,
        "subdivision levels {levels} exceed maximum {MAX_SUBDIVISION_LEVELS}"
    );
    if levels == 0 || info.vertices == 0 || info.faces == 0 {
        return Ok(());
    }
    let mut vertices = info.vertices as u64;
    let mut faces = info.faces as u64;
    let mut indices = info.corners as u64;
    for _ in 0..levels {
        // Every face edge produces at most one unique edge, and every face
        // produces one new face vertex. This is a conservative pre-allocation
        // bound for the simple subdivision plan.
        let next_vertices = vertices
            .checked_add(indices)
            .and_then(|value| value.checked_add(faces))
            .context("subdivision vertex overflow")?;
        ensure!(
            next_vertices <= MAX_VERTICES as u64,
            "subdivision exceeds vertex work bound"
        );
        let next_indices = indices
            .checked_mul(4)
            .context("subdivision index overflow")?;
        ensure!(
            next_indices <= MAX_INDICES as u64,
            "subdivision exceeds index work bound"
        );
        let next_faces = indices;
        ensure!(
            next_faces <= MAX_FACES as u64,
            "subdivision exceeds face work bound"
        );
        vertices = next_vertices;
        faces = next_faces;
        indices = next_indices;
    }
    Ok(())
}

fn check_topology(geometry: &Geometry, info: GeometryInfo) -> Result<()> {
    if info.faces != 0 {
        let mut seen = vec![0u32; info.vertices];
        for (face, pair) in geometry.face_offsets.windows(2).enumerate() {
            let stamp = (face as u32) + 1;
            let start = pair[0] as usize;
            let end = pair[1] as usize;
            for &vertex in &geometry.corner_verts[start..end] {
                let slot = &mut seen[vertex as usize];
                ensure!(*slot != stamp, "duplicate vertex in face");
                *slot = stamp;
            }
        }
    }
    if info.edges != 0 {
        let mut edges = HashSet::new();
        for &[a, b] in &geometry.edges {
            let key = if a < b { (a, b) } else { (b, a) };
            ensure!(edges.insert(key), "duplicate edge");
        }
    }
    Ok(())
}

fn per_vertex_uvs(geometry: &Geometry, info: GeometryInfo) -> Result<Vec<Vec2>> {
    let mut uvs = vec![Vec2::ZERO; info.vertices];
    let mut assigned = vec![false; info.vertices];
    for (corner, &vertex) in geometry.corner_verts.iter().enumerate() {
        let index = vertex as usize;
        let uv = Vec2::from_array(geometry.uvs[corner]);
        if assigned[index] {
            ensure!(
                uvs[index] == uv,
                "conflicting corner UVs for vertex {index} are not supported"
            );
        } else {
            assigned[index] = true;
            uvs[index] = uv;
        }
    }
    Ok(uvs)
}

fn edges_from_faces(corner_verts: &[i32], face_offsets: &[i32]) -> Result<Vec<[i32; 2]>> {
    let mut seen = HashSet::new();
    let mut edges = Vec::new();
    for pair in face_offsets.windows(2) {
        let start = pair[0] as usize;
        let end = pair[1] as usize;
        for corner in start..end {
            let a = corner_verts[corner];
            let b = corner_verts[if corner + 1 == end { start } else { corner + 1 }];
            ensure!(a != b, "self-loop edge in evaluated mesh");
            let key = if a < b { (a, b) } else { (b, a) };
            if seen.insert(key) {
                edges.push([a, b]);
            }
        }
    }
    Ok(edges)
}

/// Apply a column-major affine transform and simple subdivision to mesh
/// `index` in `scene`.
///
/// The graph is evaluated through [`ba_geonodes_gpu::NodeGraph`] with
/// [`Node::TransformGeometry`] followed by [`Node::SubdivideMesh`] on
/// [`Engine::auto`]. Inputs and work bounds are checked before allocation;
/// the scene is updated only after the evaluated mesh has been downloaded,
/// validated and converted back to the writer geometry.
pub fn geonodes(scene: &mut Scene, index: usize, transform: [f32; 16], levels: u32) -> Result<()> {
    let matrix = affine_transform(transform)?;
    let geometry = &scene
        .meshes
        .get(index)
        .with_context(|| format!("mesh index {index} out of range"))?
        .geometry;
    let info = inspect_geometry(geometry)?;
    check_work_bounds(info, levels)?;
    check_topology(geometry, info)?;

    let vertex_uvs = if info.has_uvs {
        per_vertex_uvs(geometry, info)?
    } else {
        Vec::new()
    };
    let positions: Vec<Vec3> = geometry
        .positions
        .iter()
        .map(|&point| Vec3::from_array(point))
        .collect();
    let indices: Vec<u32> = geometry
        .corner_verts
        .iter()
        .map(|&vertex| vertex as u32)
        .collect();
    let face_offsets: Vec<u32> = if geometry.face_offsets.is_empty() {
        vec![0]
    } else {
        geometry
            .face_offsets
            .iter()
            .map(|&offset| offset as u32)
            .collect()
    };
    let topology = Topology {
        indices,
        face_offsets,
    };

    let engine = Engine::auto();
    let mut input = Mesh::new(&engine, &positions, topology, &vertex_uvs)?;
    if info.has_materials {
        let materials: Vec<u32> = geometry
            .material_indices
            .iter()
            .map(|&material| material as u32)
            .collect();
        input.materials = engine.upload(&materials)?;
    }
    input.validate()?;

    let graph = NodeGraph {
        nodes: vec![
            Node::Input(input),
            Node::TransformGeometry {
                input: 0,
                transform: matrix,
            },
            Node::SubdivideMesh { input: 1, levels },
        ],
        output: 2,
    };
    let value = graph.evaluate(&engine)?;
    let output = match value {
        SocketValue::Mesh(mesh) => mesh,
        SocketValue::Instances(_) => bail!("geometry graph did not produce a mesh"),
    };
    output.validate()?;
    engine.wait()?;

    let evaluated_positions = engine.download(&output.positions)?;
    ensure!(
        evaluated_positions.len() == output.vertex_count(),
        "evaluated position count does not match vertex count"
    );
    let mut positions_out = Vec::with_capacity(evaluated_positions.len());
    for point in &evaluated_positions {
        ensure!(point.is_finite(), "non-finite evaluated position");
        positions_out.push([point.x, point.y, point.z]);
    }

    let mut corner_verts_out = Vec::with_capacity(output.topology.indices.len());
    for &vertex in &output.topology.indices {
        corner_verts_out
            .push(i32::try_from(vertex).context("evaluated vertex index does not fit the writer")?);
    }
    let mut face_offsets_out = Vec::with_capacity(output.topology.face_offsets.len());
    for &offset in &output.topology.face_offsets {
        face_offsets_out
            .push(i32::try_from(offset).context("evaluated face offset does not fit the writer")?);
    }

    let uvs_out = if info.has_uvs {
        let evaluated_uvs = engine.download(&output.uvs)?;
        ensure!(
            evaluated_uvs.len() == output.vertex_count(),
            "evaluated uv count does not match vertex count"
        );
        ensure!(
            evaluated_uvs.iter().all(|uv| uv.is_finite()),
            "non-finite evaluated uv"
        );
        let mut uvs = Vec::with_capacity(output.topology.indices.len());
        for &vertex in &output.topology.indices {
            let uv = evaluated_uvs[vertex as usize];
            uvs.push([uv.x, uv.y]);
        }
        uvs
    } else {
        Vec::new()
    };

    let materials_out = if info.has_materials {
        let evaluated_materials = engine.download(&output.materials)?;
        ensure!(
            evaluated_materials.len() == output.topology.face_count(),
            "evaluated material index count does not match face count"
        );
        let mut materials = Vec::with_capacity(evaluated_materials.len());
        for &material in &evaluated_materials {
            materials.push(
                i32::try_from(material)
                    .context("evaluated material index does not fit the writer")?,
            );
        }
        materials
    } else {
        Vec::new()
    };

    let topology_unchanged = levels == 0 || info.vertices == 0 || info.faces == 0;
    let edges_out = if topology_unchanged {
        geometry.edges.clone()
    } else {
        edges_from_faces(&corner_verts_out, &face_offsets_out)?
    };

    let updated = Geometry {
        positions: positions_out,
        edges: edges_out,
        face_offsets: face_offsets_out,
        corner_verts: corner_verts_out,
        uvs: uvs_out,
        material_indices: materials_out,
    };
    scene.meshes[index].geometry = updated;
    Ok(())
}

/// Evaluate the named armature at `frame` from `.blend` bytes and copy the
/// resulting vertex positions back to matching scene meshes.
///
/// A source mesh matches when a scene mesh has the same object name and the
/// source object has an `ARMATURE` modifier targeting the named armature.
/// Binding and evaluation use [`ba_anim::rig::Rig`] and
/// [`ba_geonodes_gpu::AnimatedRig`] on [`Engine::auto`]. All skins are
/// evaluated, downloaded, checked for finite values and checked against the
/// target vertex counts before any scene mesh is modified.
pub fn animate(scene: &mut Scene, source: &[u8], armature: &str, frame: f32) -> Result<()> {
    ensure!(frame.is_finite(), "non-finite frame");
    let file = ba_blend::Blend::parse(source).context("parse animation source")?;
    let armature_object = file
        .objects()
        .find(|object| object.name == armature)
        .with_context(|| format!("missing armature object '{armature}'"))?;
    ensure!(
        armature_object.kind == "ARMATURE",
        "object '{armature}' is not an armature"
    );
    let armature_id = armature_object.old;
    let skinned: HashSet<String> = file
        .objects()
        .filter(|object| {
            object.kind == "MESH"
                && object.modifiers.iter().any(|modifier| {
                    modifier.kind == "ARMATURE" && modifier.target == Some(armature_id)
                })
        })
        .map(|object| object.name)
        .collect();

    let mut selected = Vec::new();
    let mut seen = HashSet::new();
    for mesh in &scene.meshes {
        if skinned.contains(mesh.name.as_str()) && seen.insert(mesh.name.clone()) {
            selected.push(mesh.name.clone());
        }
    }
    ensure!(
        !selected.is_empty(),
        "no scene mesh matches meshes skinned to armature '{armature}'"
    );

    let names: Vec<&str> = selected.iter().map(String::as_str).collect();
    let rig = ba_anim::rig::Rig::read(&file, armature, &names)
        .with_context(|| format!("bind armature '{armature}'"))?;
    let mut targets = Vec::with_capacity(selected.len());
    let mut expected_counts = Vec::with_capacity(selected.len());
    for (skin_index, name) in selected.iter().enumerate() {
        let skin = rig
            .skins()
            .get(skin_index)
            .with_context(|| format!("missing skin binding for '{name}'"))?;
        let expected = skin.basis.len();
        let matches: Vec<usize> = scene
            .meshes
            .iter()
            .enumerate()
            .filter(|(_, mesh)| mesh.name == *name)
            .map(|(index, _)| index)
            .collect();
        ensure!(
            !matches.is_empty(),
            "scene mesh '{name}' is missing during animation"
        );
        for &mesh_index in &matches {
            let actual = scene.meshes[mesh_index].geometry.positions.len();
            ensure!(
                actual == expected,
                "mesh '{name}' has {actual} vertices but source skin has {expected}"
            );
        }
        targets.push(matches);
        expected_counts.push(expected);
    }

    let engine = Engine::auto();
    let mut player = AnimatedRig::prepare(&engine, rig)?;
    let (pose, evaluated) = player.evaluate(frame)?;
    ensure!(
        evaluated.len() == targets.len() && pose.skins.len() == targets.len(),
        "evaluated skin count mismatch"
    );
    let mut updates = Vec::with_capacity(evaluated.len());
    for (skin_index, mesh) in evaluated.iter().enumerate() {
        let evaluated_positions = engine.download(&mesh.positions)?;
        ensure!(
            evaluated_positions.len() == expected_counts[skin_index],
            "evaluated position count does not match source skin"
        );
        let mut positions = Vec::with_capacity(evaluated_positions.len());
        for point in evaluated_positions {
            ensure!(point.is_finite(), "non-finite evaluated vertex");
            positions.push([point.x, point.y, point.z]);
        }
        // Skin vertices are returned in animated mesh-local space. The rig
        // supplies mesh-to-armature and armature-to-world for this sample.
        let transform =
            crate::scene::transform_from_mat4(pose.world * pose.skins[skin_index].to_armature)?;
        updates.push((targets[skin_index].clone(), positions, transform));
    }
    engine.wait()?;

    for (target_meshes, positions, transform) in updates {
        for index in target_meshes {
            scene.meshes[index].transform.clone_from(&transform);
            scene.meshes[index]
                .geometry
                .positions
                .clone_from(&positions);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ba_blend::Compression;
    use ba_blend::writer::{MeshObject, Shader};

    fn shader(name: &str) -> Shader {
        Shader {
            name: name.to_owned(),
            ..Default::default()
        }
    }

    fn quad_geometry() -> Geometry {
        Geometry {
            positions: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            edges: vec![[0, 1], [1, 2], [2, 3], [3, 0]],
            face_offsets: vec![0, 4],
            corner_verts: vec![0, 1, 2, 3],
            uvs: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            material_indices: vec![1],
        }
    }

    fn scene_with(geometry: Geometry) -> Scene {
        Scene {
            materials: vec![shader("Mat0"), shader("Mat1")],
            meshes: vec![MeshObject {
                name: "Mesh".to_owned(),
                geometry,
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    fn assert_same_geometry(left: &Geometry, right: &Geometry) {
        assert_eq!(left.positions, right.positions);
        assert_eq!(left.edges, right.edges);
        assert_eq!(left.face_offsets, right.face_offsets);
        assert_eq!(left.corner_verts, right.corner_verts);
        assert_eq!(left.uvs, right.uvs);
        assert_eq!(left.material_indices, right.material_indices);
    }

    #[test]
    fn geonodes_transforms_and_subdivides() -> Result<()> {
        let mut scene = scene_with(quad_geometry());
        let matrix = Mat4::from_translation(Vec3::new(1.0, 2.0, 3.0));
        geonodes(&mut scene, 0, matrix.to_cols_array(), 1)?;
        let geometry = &scene.meshes[0].geometry;
        assert_eq!(geometry.positions.len(), 9);
        assert_eq!(geometry.face_offsets, vec![0, 4, 8, 12, 16]);
        assert_eq!(geometry.corner_verts.len(), 16);
        assert_eq!(geometry.edges.len(), 12);
        assert_eq!(geometry.uvs.len(), 16);
        assert_eq!(geometry.material_indices, vec![1, 1, 1, 1]);
        assert!(
            geometry
                .positions
                .iter()
                .all(|p| p.iter().all(|v| v.is_finite()))
        );
        let p0 = geometry.positions[0];
        assert!((p0[0] - 1.0).abs() < 1e-6);
        assert!((p0[1] - 2.0).abs() < 1e-6);
        assert!((p0[2] - 3.0).abs() < 1e-6);
        scene.encode(Compression::Raw)?;
        Ok(())
    }

    #[test]
    fn geonodes_level_zero_preserves_attributes_and_reverses_winding() -> Result<()> {
        let original = quad_geometry();
        let mut scene = scene_with(original.clone());
        let matrix = Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0));
        geonodes(&mut scene, 0, matrix.to_cols_array(), 0)?;
        let geometry = &scene.meshes[0].geometry;
        assert_eq!(geometry.positions.len(), 4);
        assert_eq!(geometry.positions[1], [-1.0, 0.0, 0.0]);
        assert_eq!(geometry.edges, original.edges);
        assert_eq!(
            geometry.uvs,
            vec![[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]]
        );
        assert_eq!(geometry.material_indices, original.material_indices);
        assert_eq!(geometry.face_offsets, vec![0, 4]);
        assert_eq!(geometry.corner_verts, vec![3, 2, 1, 0]);
        scene.encode(Compression::Raw)?;
        Ok(())
    }

    #[test]
    fn geonodes_rejects_bad_inputs_atomically() -> Result<()> {
        let original = quad_geometry();
        let mut scene = scene_with(original.clone());
        let matrix = Mat4::IDENTITY.to_cols_array();

        assert!(geonodes(&mut scene, 1, matrix, 0).is_err());
        assert_same_geometry(&scene.meshes[0].geometry, &original);

        let mut non_finite = matrix;
        non_finite[12] = f32::NAN;
        assert!(geonodes(&mut scene, 0, non_finite, 0).is_err());
        assert_same_geometry(&scene.meshes[0].geometry, &original);

        let mut non_affine = matrix;
        non_affine[15] = 2.0;
        assert!(geonodes(&mut scene, 0, non_affine, 0).is_err());
        assert_same_geometry(&scene.meshes[0].geometry, &original);

        assert!(geonodes(&mut scene, 0, matrix, MAX_SUBDIVISION_LEVELS + 1).is_err());
        assert_same_geometry(&scene.meshes[0].geometry, &original);

        let mut conflicted = original.clone();
        conflicted.positions.push([0.0, 0.0, 1.0]);
        conflicted.face_offsets = vec![0, 3, 6];
        conflicted.corner_verts = vec![0, 1, 2, 2, 1, 3];
        conflicted.uvs = vec![
            [0.0, 0.0],
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [1.0, 0.0],
            [1.0, 0.0],
        ];
        conflicted.edges.clear();
        conflicted.material_indices = vec![0, 0];
        let mut scene = scene_with(conflicted.clone());
        assert!(geonodes(&mut scene, 0, matrix, 0).is_err());
        assert_same_geometry(&scene.meshes[0].geometry, &conflicted);
        Ok(())
    }

    #[test]
    fn animate_rejects_failures_without_editing_scene() -> Result<()> {
        let mut scene = scene_with(quad_geometry());
        let original = scene.meshes[0].geometry.clone();
        let bytes = scene.encode(Compression::Raw)?;

        assert!(animate(&mut scene, b"not a blend", "Rig", 1.0).is_err());
        assert_same_geometry(&scene.meshes[0].geometry, &original);

        assert!(animate(&mut scene, &bytes, "Rig", f32::NAN).is_err());
        assert_same_geometry(&scene.meshes[0].geometry, &original);

        assert!(animate(&mut scene, &bytes, "Missing", 1.0).is_err());
        assert_same_geometry(&scene.meshes[0].geometry, &original);

        assert!(animate(&mut scene, &bytes, "Mesh", 1.0).is_err());
        assert_same_geometry(&scene.meshes[0].geometry, &original);
        Ok(())
    }
}
