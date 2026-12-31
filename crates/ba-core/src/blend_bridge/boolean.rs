//! Saved Blender Boolean modifiers evaluated with the manifold library.
//! Only closed, consistently wound solid inputs on the exact/manifold solvers
//! are accepted; everything else rejects the modifier stack before allocating
//! the CSG work buffers. UVs are interpolated from the source face recorded in
//! manifold's face provenance, and materials follow Blender's index-based
//! slot remap.
use anyhow::{Context, Result, bail, ensure};
use ba_data_abi::blend::{
    Blend,
    mesh::Mesh as BlendMesh,
    scene::{MaterialSlot, ModifierSummary, Object, ObjectType},
};
use ba_geonodes_gpu::{Engine, Mesh as Cage, Topology};
use glam::{DVec3, Mat4, Vec2, Vec3, Vec4};
use manifold_rust::{
    manifold::Manifold,
    properties::Property,
    types::{Error, MeshGL, OpType},
};
use std::collections::{HashMap, HashSet};

#[path = "cutters.rs"]
mod cutters;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Operation {
    Intersect,
    Union,
    Difference,
}

pub(super) struct Operand {
    operation: Operation,
    meshes: Vec<OperandMesh>,
}

struct OperandMesh {
    mesh: BlendMesh,
    matrix: Mat4,
    reflected: bool,
    material_remap: Vec<u32>,
}

struct FaceInfo {
    corner_start: u32,
    corner_count: u32,
    tri_start: u32,
    tri_count: u32,
    material: u32,
    smooth: u32,
}

struct TriInfo {
    face: u32,
    corners: [u32; 3],
}

struct PreparedMesh {
    positions: Vec<[f32; 3]>,
    faces: Vec<FaceInfo>,
    corner_vertex: Vec<u32>,
    corner_uv: Vec<[f32; 2]>,
    triangles: Vec<TriInfo>,
    reflected: bool,
}

impl PreparedMesh {
    fn to_mesh_gl(&self, face_base: u32, run_id: u32) -> Result<MeshGL> {
        let mut vert_properties = Vec::with_capacity(self.positions.len().saturating_mul(3));
        for p in &self.positions {
            vert_properties.extend_from_slice(p);
        }
        let mut tri_verts = Vec::with_capacity(self.triangles.len().saturating_mul(3));
        let mut face_id = Vec::with_capacity(self.triangles.len());
        for tri in &self.triangles {
            let a = self.corner_vertex[tri.corners[0] as usize];
            let b = self.corner_vertex[tri.corners[1] as usize];
            let c = self.corner_vertex[tri.corners[2] as usize];
            if self.reflected {
                tri_verts.extend_from_slice(&[a, c, b]);
            } else {
                tri_verts.extend_from_slice(&[a, b, c]);
            }
            face_id.push(
                face_base
                    .checked_add(tri.face)
                    .context("boolean face count overflow")?,
            );
        }
        Ok(MeshGL {
            num_prop: 3,
            vert_properties,
            tri_verts,
            face_id,
            run_original_id: vec![run_id],
            ..Default::default()
        })
    }

    fn uv_at(&self, face_index: usize, point: [f32; 3]) -> Result<[f32; 2]> {
        if self.corner_uv.is_empty() {
            return Ok([0.0, 0.0]);
        }
        let face = self
            .faces
            .get(face_index)
            .context("missing boolean source face")?;
        let start = face.corner_start as usize;
        let end = start
            .checked_add(face.corner_count as usize)
            .context("boolean face range overflow")?;
        for c in start..end {
            let v = self.corner_vertex[c] as usize;
            if self.positions[v] == point {
                return Ok(self.corner_uv[c]);
            }
        }
        let p = DVec3::from_array(point.map(f64::from));
        let tri_start = face.tri_start as usize;
        let tri_end = tri_start
            .checked_add(face.tri_count as usize)
            .context("boolean face range overflow")?;
        let tris = self
            .triangles
            .get(tri_start..tri_end)
            .context("invalid boolean face triangles")?;
        let mut best: Option<(f64, [f32; 2])> = None;
        for tri in tris {
            let c = tri.corners.map(|i| i as usize);
            let corner_pos = |i: usize| {
                let v = self.corner_vertex[c[i]] as usize;
                DVec3::from_array(self.positions[v].map(f64::from))
            };
            let (a, b, d) = (corner_pos(0), corner_pos(1), corner_pos(2));
            let weights = barycentric(p, a, b, d);
            let min = weights.0.min(weights.1).min(weights.2);
            let uv = weighted_uv(
                weights,
                [
                    self.corner_uv[c[0]],
                    self.corner_uv[c[1]],
                    self.corner_uv[c[2]],
                ],
            );
            if min.is_finite() && min >= -1e-5 {
                return Ok(uv);
            }
            if best.is_none_or(|(score, _)| min > score) {
                best = Some((min, uv));
            }
        }
        if let Some((_, uv)) = best {
            return Ok(uv);
        }
        let mut nearest = start;
        let mut nearest_distance = f64::INFINITY;
        for c in start..end {
            let v = self.corner_vertex[c] as usize;
            let q = DVec3::from_array(self.positions[v].map(f64::from));
            let distance = (q - p).length_squared();
            if distance < nearest_distance {
                nearest_distance = distance;
                nearest = c;
            }
        }
        Ok(self.corner_uv[nearest])
    }
}

fn barycentric(p: DVec3, a: DVec3, b: DVec3, c: DVec3) -> (f64, f64, f64) {
    let v0 = b - a;
    let v1 = c - a;
    let v2 = p - a;
    let d00 = v0.dot(v0);
    let d01 = v0.dot(v1);
    let d11 = v1.dot(v1);
    let denom = d00 * d11 - d01 * d01;
    if denom <= 0.0 || !denom.is_finite() {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let d20 = v2.dot(v0);
    let d21 = v2.dot(v1);
    let v = (d11 * d20 - d01 * d21) / denom;
    let w = (d00 * d21 - d01 * d20) / denom;
    if !v.is_finite() || !w.is_finite() {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    (1.0 - v - w, v, w)
}

fn weighted_uv(weights: (f64, f64, f64), uvs: [[f32; 2]; 3]) -> [f32; 2] {
    let mut w = [weights.0, weights.1, weights.2];
    for value in &mut w {
        if !value.is_finite() || *value < 0.0 {
            *value = 0.0;
        }
    }
    let sum = w[0] + w[1] + w[2];
    if sum <= 0.0 || !sum.is_finite() {
        w = [1.0, 0.0, 0.0];
    } else {
        for value in &mut w {
            *value /= sum;
        }
    }
    let x = (uvs[0][0] as f64 * w[0] + uvs[1][0] as f64 * w[1] + uvs[2][0] as f64 * w[2]) as f32;
    let y = (uvs[0][1] as f64 * w[0] + uvs[1][1] as f64 * w[1] + uvs[2][1] as f64 * w[2]) as f32;
    [x, y]
}

fn material_remap(target: &[MaterialSlot], source: &[MaterialSlot], same_file: bool) -> Vec<u32> {
    if source.is_empty() {
        return vec![0];
    }
    let mut remap = Vec::with_capacity(source.len());
    for i in 0..source.len() {
        remap.push(if i < target.len() { i as u32 } else { 0 });
    }
    let mut by_material = HashMap::new();
    for (i, slot) in target.iter().enumerate() {
        if same_file && slot.material != 0 {
            by_material.entry(slot.material).or_insert(i as u32);
        }
    }
    for (i, slot) in source.iter().enumerate() {
        if same_file && i < target.len() && target[i].material == slot.material {
            continue;
        }
        if same_file
            && slot.material != 0
            && let Some(&mapped) = by_material.get(&slot.material)
        {
            remap[i] = mapped;
        }
    }
    remap
}

fn validate_operand_mesh(mesh: &BlendMesh) -> Result<()> {
    ensure!(
        mesh.positions.len() <= u32::MAX as usize && mesh.corner_verts.len() <= u32::MAX as usize,
        "boolean operand too large"
    );
    ensure!(
        mesh.uvs.is_empty() || mesh.uvs.len() == mesh.corner_verts.len(),
        "invalid boolean operand UV domain"
    );
    ensure!(
        mesh.positions
            .iter()
            .all(|p| p.iter().all(|value| value.is_finite())),
        "non-finite boolean operand position"
    );
    ensure!(
        mesh.uvs.iter().flatten().all(|value| value.is_finite()),
        "non-finite boolean operand UV"
    );
    Ok(())
}

fn linked_base_dir(
    root_dir: &std::path::Path,
    linked: &ba_data_abi::blend::scene::LinkedFiles<'_>,
    file_idx: usize,
) -> std::path::PathBuf {
    if file_idx == 0 {
        return root_dir.to_path_buf();
    }
    let Some(path) = linked.path(file_idx) else {
        return root_dir.to_path_buf();
    };
    root_dir
        .join(path)
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .map_or_else(|| root_dir.to_path_buf(), std::path::Path::to_path_buf)
}

fn decode_operand_resolved(
    file: &Blend<'_>,
    linked: Option<&ba_data_abi::blend::scene::LinkedFiles<'_>>,
    target: &Object,
    cutter: &cutters::ResolvedCutter,
    remaining: &mut usize,
    nodes: Option<&super::nodes_mesh::NodesContext<'_>>,
) -> Result<OperandMesh> {
    let operand = &cutter.object;
    ensure!(
        operand.ty == ObjectType::Mesh,
        "boolean operand '{}' is not a mesh",
        operand.name
    );
    let same_file = cutter.file_idx == 0;
    let doc = if same_file {
        file
    } else {
        linked
            .and_then(|l| l.blend(cutter.file_idx))
            .with_context(|| format!("missing linked library for cutter '{}'", operand.name))?
    };

    let (mesh_doc, mesh_old) = if let Some(linked) = linked
        && doc
            .get(operand.data)
            .is_some_and(|v| v.ptr("id.lib") != 0 || v.ty() == "ID")
    {
        let (mf, mo) = linked
            .resolve(cutter.file_idx, operand.data)
            .with_context(|| format!("unresolved linked mesh for cutter '{}'", operand.name))?;
        let md = if mf == 0 {
            file
        } else {
            linked
                .blend(mf)
                .with_context(|| format!("missing linked mesh file for '{}'", operand.name))?
        };
        (md, mo)
    } else {
        (doc, operand.data)
    };

    let data = mesh_doc
        .get(mesh_old)
        .filter(|value| value.ty() == "Mesh")
        .context("missing boolean operand mesh")?;
    let has_mods = operand
        .modifiers
        .iter()
        .any(|m| m.show_render && !super::skip_in_stack(&m.kind));
    let has_keys = data.ptr("key") != 0;

    let mesh = if same_file
        && (has_mods || has_keys)
        && let Some(nodes) = nodes
    {
        let evaluated = super::target_mesh(file, operand.old, remaining, nodes)
            .with_context(|| format!("boolean operand '{}' modifier stack", operand.name))?;
        super::charge(
            remaining,
            evaluated
                .positions
                .len()
                .saturating_add(evaluated.corner_verts.len()),
        )?;
        evaluated
    } else if !same_file && (has_mods || has_keys) {
        let points = usize::try_from(data.int("verts_num").max(data.int("totvert")))?;
        let corners = usize::try_from(data.int("corners_num").max(data.int("totloop")))?;
        super::charge(remaining, points.saturating_add(corners))?;
        let mut base = mesh_doc
            .mesh(mesh_old)
            .with_context(|| format!("boolean operand mesh '{}'", operand.name))?;
        if has_keys {
            let frame = super::nodes_mesh::saved_frame(doc).unwrap_or(1.0);
            base.positions = super::super::shapes::positions(mesh_doc, &base, frame)?;
            base.normals.clear();
            base.custom_normals = None;
        }
        if has_mods {
            let lib_objects: Vec<Object> = doc.objects().collect();
            let skins = HashMap::new();
            let poses = HashMap::new();
            let mut worlds = HashMap::with_capacity(lib_objects.len());
            for o in &lib_objects {
                if let Some(w) = doc.object_world(o.old) {
                    worlds.insert(o.old, Mat4::from_cols_array_2d(&w));
                } else {
                    worlds.insert(o.old, Mat4::from_cols_array_2d(&o.matrix_world));
                }
            }
            let lib_dir = nodes
                .and_then(|n| n.base_dir)
                .zip(linked)
                .map(|(dir, l)| linked_base_dir(dir, l, cutter.file_idx));
            let mut lib_nodes = super::NodesContext::new(&lib_objects, &skins, &worlds, &poses);
            if let Some(ref d) = lib_dir {
                lib_nodes = lib_nodes.with_base_dir(d);
            }
            lib_nodes.active.borrow_mut().push(operand.old);
            let slots: Vec<super::Id> = vec![[0u8; 16]; operand.material_slots.len().max(1)];
            let mut eval_cage = None;
            super::lower_in_with_cage(
                doc,
                &mut base,
                operand,
                &slots,
                None,
                remaining,
                &lib_nodes,
                Some(&mut eval_cage),
            )
            .with_context(|| format!("linked boolean operand '{}' modifier stack", operand.name))?;
            eval_cage.context("linked boolean operand did not produce a polygon mesh")?
        } else {
            base
        }
    } else {
        if nodes.is_none() {
            let raw = doc
                .get(operand.old)
                .context("missing boolean operand object")?;
            ensure!(
                raw.ptr("constraints.first") == 0,
                "boolean operand '{}' has constraints",
                operand.name
            );
            ensure!(
                raw.ptr("adt") == 0,
                "boolean operand '{}' is animated",
                operand.name
            );
            let mut parent = raw.ptr("parent");
            let mut seen = HashSet::new();
            while parent != 0 {
                ensure!(seen.insert(parent), "invalid boolean operand parent chain");
                let value = doc.get(parent).context("missing boolean operand parent")?;
                ensure!(
                    value.ty() == "Object",
                    "boolean operand '{}' has a non-object parent",
                    operand.name
                );
                ensure!(
                    value.ptr("id.lib") == 0,
                    "boolean operand '{}' has a linked parent",
                    operand.name
                );
                ensure!(
                    value.ptr("adt") == 0 && value.ptr("constraints.first") == 0,
                    "boolean operand '{}' has an animated or constrained parent",
                    operand.name
                );
                ensure!(
                    value.int("partype") & 15 == 0,
                    "boolean operand '{}' has an invalid parent space",
                    operand.name
                );
                parent = value.ptr("parent");
            }
            ensure!(
                raw.int("partype") & 15 == 0,
                "boolean operand '{}' has an invalid parent space",
                operand.name
            );
            ensure!(!has_mods, "boolean operand '{}' has modifiers", operand.name);
            ensure!(
                !has_keys,
                "boolean operand '{}' has shape keys",
                operand.name
            );
        }
        // Account for shared cutters at every use, before decoding any
        // variable-size mesh streams into the stack.
        let points = usize::try_from(data.int("verts_num").max(data.int("totvert")))?;
        let corners = usize::try_from(data.int("corners_num").max(data.int("totloop")))?;
        super::charge(remaining, points.saturating_add(corners))?;
        mesh_doc
            .mesh(mesh_old)
            .with_context(|| format!("boolean operand mesh '{}'", operand.name))?
    };
    validate_operand_mesh(&mesh)?;

    let target_world = nodes
        .and_then(|n| n.worlds.get(&target.old).copied())
        .map(|m| m.to_cols_array_2d())
        .or_else(|| file.object_world(target.old))
        .unwrap_or(target.matrix_world);
    let mut operand_world = if same_file {
        nodes
            .and_then(|n| n.worlds.get(&operand.old).copied())
            .unwrap_or_else(|| Mat4::from_cols_array_2d(&operand.matrix_world))
    } else {
        doc.object_world(operand.old)
            .map(|m| Mat4::from_cols_array_2d(&m))
            .unwrap_or_else(|| Mat4::from_cols_array_2d(&operand.matrix_world))
    };
    if let Some(prefix) = cutter.instance_xform {
        operand_world = prefix * operand_world;
    }
    let (matrix, reflected) = relative_transform(&target_world, &operand_world.to_cols_array_2d())?;

    let material_remap =
        material_remap(&target.material_slots, &operand.material_slots, same_file);
    Ok(OperandMesh {
        mesh,
        matrix,
        reflected,
        material_remap,
    })
}

/// Convert Blender's row-vector object matrices to the operand-to-target
/// transform in glam's column-vector layout. The determinant sign is taken
/// from the relative transform so reflected operands keep outward winding.
fn relative_transform(target: &[[f32; 4]; 4], operand: &[[f32; 4]; 4]) -> Result<(Mat4, bool)> {
    let target_world = Mat4::from_cols_array_2d(target);
    let operand_world = Mat4::from_cols_array_2d(operand);
    ensure!(target_world.is_finite(), "invalid boolean target transform");
    let target_det = target_world.determinant();
    ensure!(
        target_det.is_finite() && target_det != 0.0,
        "singular boolean target transform"
    );
    let inverse = target_world.inverse();
    ensure!(inverse.is_finite(), "singular boolean target transform");
    ensure!(
        operand_world.is_finite(),
        "invalid boolean operand transform"
    );
    let operand_det = operand_world.determinant();
    ensure!(
        operand_det.is_finite() && operand_det != 0.0,
        "singular boolean operand transform"
    );
    let matrix = inverse * operand_world;
    ensure!(matrix.is_finite(), "invalid boolean operand transform");
    let relative_det = matrix.determinant();
    ensure!(
        relative_det.is_finite() && relative_det != 0.0,
        "singular boolean operand transform"
    );
    Ok((matrix, relative_det < 0.0))
}

#[allow(dead_code)]
pub(super) fn decode(
    file: &Blend<'_>,
    object: &Object,
    m: &ModifierSummary,
    remaining: &mut usize,
) -> Result<Operand> {
    decode_with_nodes(file, object, m, remaining, None)
}

pub(super) fn decode_with_nodes(
    file: &Blend<'_>,
    object: &Object,
    m: &ModifierSummary,
    remaining: &mut usize,
    nodes: Option<&super::nodes_mesh::NodesContext<'_>>,
) -> Result<Operand> {
    let value = file.get(m.old).context("missing boolean modifier")?;
    ensure!(value.ty() == "BooleanModifierData", "invalid boolean modifier");
    let operation = match if value.field("operation").is_some() {
        value.int("operation")
    } else {
        2
    } {
        0 => Operation::Intersect,
        1 => Operation::Union,
        2 => Operation::Difference,
        _ => bail!("invalid boolean operation"),
    };
    let solver = if value.field("solver").is_some() {
        value.int("solver")
    } else {
        1
    };
    // FLOAT (0), EXACT (1), and MANIFOLD (2) all evaluate cleanly on closed
    // manifold solids through manifold-rust.
    ensure!(matches!(solver, 0..=2), "invalid boolean solver");
    let material_mode = if value.field("material_mode").is_some() {
        value.int("material_mode")
    } else {
        0
    };
    ensure!(matches!(material_mode, 0 | 1), "invalid boolean material mode");
    let flag = if value.field("flag").is_some() {
        value.int("flag")
    } else {
        2
    };
    // Bits: 1 = use_self, 2 = OBJECT, 4 = COLLECTION, 8 = use_hole_tolerant.
    ensure!(flag & !(1 | 2 | 4 | 8) == 0, "invalid boolean flag");

    let has_libraries = file.libraries().next().is_some();
    let linked_files = if has_libraries {
        nodes
            .and_then(|n| n.base_dir)
            .map(|dir| file.open_linked_files(dir))
    } else {
        None
    };
    let linked = linked_files.as_ref();

    let mut operands = Vec::new();
    if flag & 2 != 0 {
        let ptr = value.ptr("object");
        ensure!(ptr != 0, "boolean modifier has no object operand");
        ensure!(
            ptr != object.old,
            "boolean operand references target object"
        );
        let raw = file.get(ptr).context("missing boolean operand object")?;
        if raw.ptr("id.lib") != 0 || raw.ty() == "ID" {
            let l = linked.context("linked boolean operand requires a library base directory")?;
            let (def_file, def_old) = l
                .resolve(0, ptr)
                .context("unresolved linked boolean operand object")?;
            let def_doc = if def_file == 0 {
                file
            } else {
                l.blend(def_file)
                    .context("missing linked boolean operand library")?
            };
            let obj = def_doc
                .object(def_old)
                .context("missing linked boolean operand object")?;
            operands.push(cutters::ResolvedCutter {
                file_idx: def_file,
                object: obj,
                instance_xform: None,
            });
        } else {
            let obj = file.object(ptr).context("missing boolean operand object")?;
            operands.push(cutters::ResolvedCutter {
                file_idx: 0,
                object: obj,
                instance_xform: None,
            });
        }
    } else if flag & 4 != 0 {
        let ptr = value.ptr("collection");
        let world_of = |file_idx: usize, obj: &Object| -> Mat4 {
            if file_idx == 0
                && let Some(w) = nodes.and_then(|n| n.worlds.get(&obj.old).copied())
            {
                return w;
            }
            if file_idx > 0
                && let Some(doc) = linked.and_then(|l| l.blend(file_idx))
                && let Some(w) = doc.object_world(obj.old)
            {
                return Mat4::from_cols_array_2d(&w);
            }
            Mat4::from_cols_array_2d(&obj.matrix_world)
        };
        operands = cutters::collection_resolved(file, linked, ptr, object.old, &world_of)?;
    } else {
        bail!("invalid boolean operand type");
    }
    let mut meshes = Vec::with_capacity(operands.len());
    for operand in &operands {
        meshes.push(decode_operand_resolved(
            file, linked, object, operand, remaining, nodes,
        )?);
    }
    Ok(Operand { operation, meshes })
}

/// The exact solver's input triangulation (`polyfill_triangulate_poly`):
/// quads by the first-third flip test, larger faces by polyfill on the
/// projection along the negated face normal. A face whose ear clipping
/// runs out of work keeps the bounded triangulator.
pub(super) fn solver_triangles(points: &[[f32; 3]], output: &mut Vec<[usize; 3]>) -> Result<()> {
    use super::super::geometry::corner_tris;
    output.clear();
    let at = |i: usize| DVec3::from_array(points[i].map(f64::from));
    match points.len() {
        3 => output.push([0, 1, 2]),
        4 => {
            let (d12, d13, d14) = (at(1) - at(0), at(2) - at(0), at(3) - at(0));
            if d12.cross(d13).dot(d14.cross(d13)) > 0. {
                output.extend([[0, 1, 3], [1, 2, 3]]);
            } else {
                output.extend([[0, 1, 2], [0, 2, 3]]);
            }
        }
        n => {
            let mut newell = DVec3::ZERO;
            let mut previous = at(n - 1);
            for i in 0..n {
                let current = at(i);
                newell += DVec3::new(
                    (previous.y - current.y) * (previous.z + current.z),
                    (previous.z - current.z) * (previous.x + current.x),
                    (previous.x - current.x) * (previous.y + current.y),
                );
                previous = current;
            }
            let no = -newell.as_vec3().normalize_or_zero();
            let planar = no.x * no.x + no.y * no.y;
            let (n1, n2) = if planar > f32::EPSILON {
                let d = 1. / planar.sqrt();
                let n1 = Vec3::new(no.y * d, -no.x * d, 0.);
                (
                    n1,
                    Vec3::new(-no.z * n1.y, no.z * n1.x, no.x * n1.y - no.y * n1.x),
                )
            } else {
                (Vec3::new(if no.z < 0. { -1. } else { 1. }, 0., 0.), Vec3::Y)
            };
            let coords: Vec<[f32; 2]> = points
                .iter()
                .map(|&p| [n1.dot(Vec3::from_array(p)), n2.dot(Vec3::from_array(p))])
                .collect();
            if !corner_tris::polyfill(&coords, output) {
                crate::triangulate::triangles(n, |i| points[i], output)?;
            }
        }
    }
    Ok(())
}
fn build_prepared(
    positions: Vec<[f32; 3]>,
    face_offsets: &[u32],
    corner_vertex: Vec<u32>,
    corner_uv: Vec<[f32; 2]>,
    face_materials: Vec<u32>,
    face_smooth: Vec<u32>,
    reflected: bool,
) -> Result<PreparedMesh> {
    ensure!(
        !face_offsets.is_empty()
            && face_offsets[0] == 0
            && face_offsets.last().copied().unwrap_or_default() as usize == corner_vertex.len(),
        "invalid boolean topology"
    );
    let face_count = face_offsets.len() - 1;
    ensure!(
        face_materials.len() == face_count && face_smooth.len() == face_count,
        "invalid boolean face attributes"
    );
    ensure!(
        corner_uv.is_empty() || corner_uv.len() == corner_vertex.len(),
        "invalid boolean UV domain"
    );
    ensure!(
        corner_vertex
            .iter()
            .all(|&v| (v as usize) < positions.len()),
        "boolean vertex out of range"
    );
    let mut faces = Vec::with_capacity(face_count);
    let mut triangles = Vec::new();
    let mut local = Vec::new();
    let mut points = Vec::new();
    for (face_index, pair) in face_offsets.windows(2).enumerate() {
        let start = pair[0] as usize;
        let end = pair[1] as usize;
        ensure!(end >= start && end - start >= 3, "invalid boolean face");
        let len = end - start;
        points.clear();
        points.extend((start..end).map(|c| positions[corner_vertex[c] as usize]));
        solver_triangles(&points, &mut local)?;
        let tri_start = u32::try_from(triangles.len()).context("too many boolean triangles")?;
        for triangle in &local {
            ensure!(
                triangle.iter().all(|&i| i < len),
                "invalid boolean triangulation"
            );
            let corners = [
                u32::try_from(start + triangle[0]).context("boolean topology too large")?,
                u32::try_from(start + triangle[1]).context("boolean topology too large")?,
                u32::try_from(start + triangle[2]).context("boolean topology too large")?,
            ];
            let verts = corners.map(|i| corner_vertex[i as usize]);
            ensure!(
                verts[0] != verts[1] && verts[1] != verts[2] && verts[0] != verts[2],
                "degenerate boolean face"
            );
            ensure!(
                triangles.len() < u32::MAX as usize,
                "too many boolean triangles"
            );
            triangles.push(TriInfo {
                face: u32::try_from(face_index).context("boolean topology too large")?,
                corners,
            });
        }
        let tri_count = u32::try_from(triangles.len())
            .context("too many boolean triangles")?
            .checked_sub(tri_start)
            .context("boolean triangulation overflow")?;
        faces.push(FaceInfo {
            corner_start: u32::try_from(start).context("boolean topology too large")?,
            corner_count: u32::try_from(len).context("boolean topology too large")?,
            tri_start,
            tri_count,
            material: face_materials[face_index],
            smooth: face_smooth[face_index],
        });
    }
    Ok(PreparedMesh {
        positions,
        faces,
        corner_vertex,
        corner_uv,
        triangles,
        reflected,
    })
}

fn prepare_target(cage: &Cage, uv: &[[f32; 2]]) -> Result<PreparedMesh> {
    let raw_positions = cage.positions.cpu()?;
    let mut positions = Vec::with_capacity(raw_positions.len());
    for p in raw_positions {
        let position = p.truncate().to_array();
        ensure!(
            position.iter().all(|value| value.is_finite()),
            "non-finite cage position"
        );
        positions.push(position);
    }
    let materials = cage.materials.cpu()?;
    let smooth = cage.smooth.cpu()?;
    let face_count = cage.topology.face_count();
    ensure!(
        materials.len() == face_count && smooth.len() == face_count,
        "invalid cage attribute domain"
    );
    let corner_vertex = cage.topology.indices.clone();
    ensure!(
        corner_vertex.len() <= u32::MAX as usize,
        "boolean cage too large"
    );
    let corner_uv = if uv.is_empty() {
        Vec::new()
    } else {
        ensure!(uv.len() == corner_vertex.len(), "invalid UV domain");
        ensure!(
            uv.iter().flatten().all(|value| value.is_finite()),
            "non-finite UV"
        );
        uv.to_vec()
    };
    let face_offsets = cage.topology.face_offsets.clone();
    ensure!(
        !face_offsets.is_empty()
            && face_offsets[0] == 0
            && face_offsets.last().copied().unwrap_or_default() as usize == corner_vertex.len(),
        "invalid cage topology"
    );
    build_prepared(
        positions,
        &face_offsets,
        corner_vertex,
        corner_uv,
        materials.to_vec(),
        smooth.to_vec(),
        false,
    )
}

fn prepare_operand(operand: &OperandMesh) -> Result<PreparedMesh> {
    let mesh = &operand.mesh;
    ensure!(
        mesh.positions.len() <= u32::MAX as usize && mesh.corner_verts.len() <= u32::MAX as usize,
        "boolean operand too large"
    );
    let mut positions = Vec::with_capacity(mesh.positions.len());
    for p in &mesh.positions {
        let transformed = operand.matrix.transform_point3(Vec3::from_array(*p));
        let position = transformed.to_array();
        ensure!(
            position.iter().all(|value| value.is_finite()),
            "boolean operand transform produced a non-finite position"
        );
        positions.push(position);
    }
    let mut face_offsets = Vec::with_capacity(mesh.face_offsets.len().max(1));
    if mesh.face_offsets.is_empty() {
        ensure!(
            mesh.corner_verts.is_empty(),
            "missing boolean operand face offsets"
        );
        face_offsets.push(0);
    } else {
        ensure!(
            mesh.face_offsets[0] == 0,
            "invalid boolean operand face offsets"
        );
        ensure!(
            *mesh.face_offsets.last().unwrap() >= 0
                && *mesh.face_offsets.last().unwrap() as usize == mesh.corner_verts.len(),
            "invalid boolean operand face offsets"
        );
        let mut previous = 0;
        for &offset in &mesh.face_offsets {
            ensure!(offset >= previous, "invalid boolean operand face offsets");
            previous = offset;
            face_offsets.push(u32::try_from(offset).context("boolean operand topology too large")?);
        }
    }
    let face_count = face_offsets.len() - 1;
    let mut corner_vertex = Vec::with_capacity(mesh.corner_verts.len());
    for &vertex in &mesh.corner_verts {
        ensure!(vertex >= 0, "boolean operand vertex out of range");
        let vertex = u32::try_from(vertex).context("boolean operand topology too large")?;
        ensure!(
            (vertex as usize) < positions.len(),
            "boolean operand vertex out of range"
        );
        corner_vertex.push(vertex);
    }
    ensure!(
        face_offsets.last().copied().unwrap_or_default() as usize == corner_vertex.len(),
        "invalid boolean operand face offsets"
    );
    let corner_uv = if mesh.uvs.is_empty() {
        Vec::new()
    } else {
        ensure!(
            mesh.uvs.len() == corner_vertex.len(),
            "invalid boolean operand UV domain"
        );
        let uv: Vec<[f32; 2]> = mesh.uvs.iter().copied().collect();
        ensure!(
            uv.iter().flatten().all(|value| value.is_finite()),
            "non-finite boolean operand UV"
        );
        uv
    };
    let mut face_materials = Vec::with_capacity(face_count);
    for face in 0..face_count {
        let raw = mesh.material_indices.get(face).copied().unwrap_or(0);
        let mapped = if raw < 0 {
            0
        } else {
            operand
                .material_remap
                .get(raw as usize)
                .copied()
                .unwrap_or(0)
        };
        face_materials.push(mapped);
    }
    let face_smooth: Vec<u32> = (0..face_count)
        .map(|face| u32::from(!mesh.sharp_face.get(face).copied().unwrap_or(false)))
        .collect();
    build_prepared(
        positions,
        &face_offsets,
        corner_vertex,
        corner_uv,
        face_materials,
        face_smooth,
        operand.reflected,
    )
}

fn build_solid(mesh: &PreparedMesh, face_base: u32, run_id: u32) -> Result<Option<Manifold>> {
    if mesh.triangles.is_empty() {
        return Ok(None);
    }
    let gl = mesh.to_mesh_gl(face_base, run_id)?;
    let solid = Manifold::from_mesh_gl(&gl);
    ensure!(
        solid.status() == Error::NoError,
        "boolean requires closed manifold geometry: {}",
        solid.status()
    );
    ensure!(!solid.is_empty(), "boolean input has no solid volume");
    let volume = solid.as_impl().get_property(Property::Volume);
    ensure!(
        volume.is_finite() && volume > 0.0,
        "boolean requires closed outward-facing solids"
    );
    Ok(Some(solid))
}

fn combine(a: Manifold, b: &Manifold, op: OpType) -> Result<Manifold> {
    let result = a.boolean(b, op);
    ensure!(
        result.status() == Error::NoError,
        "boolean operation failed: {}",
        result.status()
    );
    Ok(result)
}

struct MergeEdge {
    len_squared: f64,
    v1: u32,
    left: usize,
    right: usize,
    dissolvable: bool,
}

/// merge_tris_for_face: the output triangles of one source face joined by
/// dissolving, longest first, every triangulation edge whose removal leaves
/// a face with one boundary and no repeated vertex. `rank` orders vertices
/// as the solver's arena does; `quad` is the source face when the two
/// triangles may still be exactly it.
pub(super) fn merge_tris_for_face(
    tris: &[[u32; 3]],
    quad: Option<&[u32]>,
    positions: &[[f32; 3]],
    rank: &dyn Fn(u32) -> (usize, usize, usize),
    faces_out: &mut Vec<Vec<u32>>,
) {
    if tris.len() <= 1 {
        faces_out.extend(tris.iter().map(|t| t.to_vec()));
        return;
    }
    let at = |v: u32| DVec3::from_array(positions[v as usize].map(f64::from));
    let normal = |t: &[u32; 3]| (at(t[1]) - at(t[0])).cross(at(t[2]) - at(t[0]));
    let Some(first_normal) = tris.iter().map(&normal).find(|n| n.length_squared() > 0.) else {
        faces_out.extend(tris.iter().map(|t| t.to_vec()));
        return;
    };
    if tris.len() == 2
        && normal(&tris[0]).dot(normal(&tris[1])) > 0.
        && let Some(quad) = quad
        && quad.len() == 4
    {
        let (a, b) = (tris[0], tris[1]);
        for i in 0..3 {
            for j in 0..3 {
                if a[(i + 1) % 3] == b[j] && a[i] == b[(j + 1) % 3] {
                    let face = [a[(i + 1) % 3], a[(i + 2) % 3], a[i], b[(j + 2) % 3]];
                    if (0..4).any(|shift| (0..4).all(|k| face[(k + shift) % 4] == quad[k])) {
                        faces_out.push(quad.to_vec());
                        return;
                    }
                }
            }
        }
    }
    let mut merged = vec![false; tris.len()];
    for norm in [first_normal, -first_normal] {
        let mut faces: Vec<(Vec<u32>, Vec<usize>, bool)> = Vec::new();
        let mut edges: Vec<MergeEdge> = Vec::new();
        let mut edge_map: HashMap<(u32, u32), usize> = HashMap::new();
        for (tri, merged) in tris.iter().zip(&mut merged) {
            if norm.dot(normal(tri)) <= 0. {
                continue;
            }
            *merged = true;
            let f = faces.len();
            let mut face_edges = Vec::with_capacity(3);
            for i in 0..3 {
                let (va, vb) = (tri[i], tri[(i + 1) % 3]);
                let (v1, v2) = if rank(va) < rank(vb) {
                    (va, vb)
                } else {
                    (vb, va)
                };
                let index = *edge_map.entry((v1, v2)).or_insert_with(|| {
                    edges.push(MergeEdge {
                        len_squared: (at(v2) - at(v1)).length_squared(),
                        v1,
                        left: usize::MAX,
                        right: usize::MAX,
                        dissolvable: true,
                    });
                    edges.len() - 1
                });
                let edge = &mut edges[index];
                let side = if edge.v1 == va {
                    &mut edge.left
                } else {
                    &mut edge.right
                };
                if *side != usize::MAX {
                    edge.dissolvable = false;
                } else {
                    *side = f;
                }
                face_edges.push(index);
            }
            faces.push((tri.to_vec(), face_edges, false));
        }
        let mut order: Vec<usize> = (0..edges.len())
            .filter(|&e| {
                edges[e].dissolvable && edges[e].left != usize::MAX && edges[e].right != usize::MAX
            })
            .collect();
        order.sort_by(|&a, &b| edges[b].len_squared.total_cmp(&edges[a].len_squared));
        for me in order {
            let (left, right) = (edges[me].left, edges[me].right);
            if left == usize::MAX || right == usize::MAX {
                continue;
            }
            let a_start = faces[left].1.iter().position(|&e| e == me).unwrap_or(0);
            let b_start = faces[right].1.iter().position(|&e| e == me).unwrap_or(0);
            let (alen, blen) = (faces[left].0.len(), faces[right].0.len());
            let shared_again =
                (1..alen).any(|k| edges[faces[left].1[(a_start + k) % alen]].right == right);
            let (end_a, end_b) = (faces[left].0[a_start], faces[left].0[(a_start + 1) % alen]);
            let touching = faces[left]
                .0
                .iter()
                .any(|v| *v != end_a && *v != end_b && faces[right].0.contains(v));
            if shared_again || touching {
                continue;
            }
            let mut verts = faces[left].0[..a_start].to_vec();
            let mut face_edges = faces[left].1[..a_start].to_vec();
            for k in 1..blen {
                let bi = (b_start + k) % blen;
                let (v, e) = (faces[right].0[bi], faces[right].1[bi]);
                verts.push(v);
                face_edges.push(e);
                if edges[e].v1 == v {
                    edges[e].left = left;
                } else {
                    edges[e].right = left;
                }
            }
            verts.extend_from_slice(&faces[left].0[a_start + 1..]);
            face_edges.extend_from_slice(&faces[left].1[a_start + 1..]);
            faces[right].2 = true;
            faces[left].0 = verts;
            faces[left].1 = face_edges;
            edges[me].left = usize::MAX;
            edges[me].right = usize::MAX;
        }
        faces_out.extend(faces.into_iter().filter(|face| !face.2).map(|face| face.0));
    } // A triangle at right angles to the first one, or flattened by the f32
    // positions, is in neither pass; it stays a face of its own.
    faces_out.extend(
        tris.iter()
            .zip(&merged)
            .filter(|(_, merged)| !**merged)
            .map(|(tri, _)| tri.to_vec()),
    );
}
fn resolve_source<'a>(
    face_id: u32,
    base: &'a PreparedMesh,
    ops: &'a [PreparedMesh],
    op_bases: &[u32],
) -> Result<(&'a PreparedMesh, usize)> {
    let id = face_id as usize;
    if id < base.faces.len() {
        return Ok((base, id));
    }
    for (op, &base_face) in ops.iter().zip(op_bases) {
        let start = base_face as usize;
        let end = start
            .checked_add(op.faces.len())
            .context("boolean face range overflow")?;
        if id >= start && id < end {
            return Ok((op, id - start));
        }
    }
    bail!("boolean result face provenance out of range")
}

fn empty_cage(engine: &Engine) -> Result<Cage> {
    Cage::from_parts(
        engine,
        engine.upload::<Vec4>(&[])?,
        engine.upload::<Vec2>(&[])?,
        Topology::default(),
        engine.upload::<u32>(&[])?,
        engine.upload::<u32>(&[])?,
    )
}

pub(super) fn apply(
    engine: &Engine,
    cage: &Cage,
    uv: &mut Vec<[f32; 2]>,
    operand: &Operand,
    remaining: &mut usize,
) -> Result<Cage> {
    cage.validate()?;
    ensure!(
        uv.is_empty() || uv.len() == cage.topology.indices.len(),
        "invalid UV domain"
    );
    let base_vertices = cage.vertex_count();
    let base_corners = cage.topology.indices.len();
    let mut operand_vertices = 0usize;
    let mut operand_corners = 0usize;
    for mesh in &operand.meshes {
        operand_vertices = operand_vertices.saturating_add(mesh.mesh.positions.len());
        operand_corners = operand_corners.saturating_add(mesh.mesh.corner_verts.len());
    }
    let input_work = base_vertices
        .saturating_add(base_corners)
        .saturating_add(operand_vertices)
        .saturating_add(operand_corners);
    super::charge(remaining, input_work)?;

    let base = prepare_target(cage, uv)?;
    let mut prepared_ops = Vec::with_capacity(operand.meshes.len());
    for mesh in &operand.meshes {
        prepared_ops.push(prepare_operand(mesh)?);
    }

    let mut next_face = u32::try_from(base.faces.len()).context("too many boolean faces")?;
    ensure!(next_face <= i32::MAX as u32, "too many boolean faces");
    let mut op_bases = Vec::with_capacity(prepared_ops.len());
    for op in &prepared_ops {
        let faces = u32::try_from(op.faces.len()).context("too many boolean faces")?;
        let end = next_face
            .checked_add(faces)
            .context("too many boolean faces")?;
        ensure!(end <= i32::MAX as u32, "too many boolean faces");
        op_bases.push(next_face);
        next_face = end;
    }

    let base_solid = build_solid(&base, 0, 0)?;
    let mut op_solids = Vec::with_capacity(prepared_ops.len());
    for (index, op) in prepared_ops.iter().enumerate() {
        op_solids.push(build_solid(
            op,
            op_bases[index],
            u32::try_from(index + 1).context("too many boolean operands")?,
        )?);
    }

    let result = match operand.operation {
        Operation::Union => {
            let mut accumulated = base_solid;
            for solid in op_solids.into_iter().flatten() {
                accumulated = Some(match accumulated {
                    Some(current) => combine(current, &solid, OpType::Add)?,
                    None => solid,
                });
            }
            accumulated
        }
        Operation::Difference => {
            let mut accumulated = base_solid;
            for solid in op_solids.into_iter().flatten() {
                let Some(current) = accumulated else {
                    break;
                };
                accumulated = Some(combine(current, &solid, OpType::Subtract)?);
            }
            accumulated
        }
        Operation::Intersect => {
            if operand.meshes.is_empty() {
                base_solid
            } else {
                let mut accumulated = base_solid;
                for solid in op_solids {
                    accumulated = match (accumulated, solid) {
                        (Some(current), Some(cutter)) => {
                            Some(combine(current, &cutter, OpType::Intersect)?)
                        }
                        _ => None,
                    };
                    if accumulated.is_none() {
                        break;
                    }
                }
                accumulated
            }
        }
    };

    let output = match &result {
        Some(solid) => {
            ensure!(
                solid.status() == Error::NoError,
                "boolean result invalid: {}",
                solid.status()
            );
            solid.get_mesh_gl(-1)
        }
        None => MeshGL {
            num_prop: 3,
            ..Default::default()
        },
    };
    ensure!(
        output.num_prop == 3
            && output.vert_properties.len().is_multiple_of(3)
            && output.tri_verts.len().is_multiple_of(3)
            && output.face_id.len() == output.tri_verts.len() / 3,
        "unexpected boolean result mesh layout"
    );
    let output_vertices = output.vert_properties.len() / 3;
    let output_tris = output.tri_verts.len() / 3;
    let output_corners = output_tris
        .checked_mul(3)
        .context("boolean result too large")?;
    super::charge(remaining, output_vertices.saturating_add(output_corners))?;

    if output_tris == 0 {
        *uv = Vec::new();
        return empty_cage(engine);
    }
    ensure!(
        output_vertices <= u32::MAX as usize,
        "boolean result too large"
    );
    let mut raw_positions = Vec::with_capacity(output_vertices);
    for chunk in output.vert_properties.as_chunks::<3>().0 {
        ensure!(
            chunk.iter().all(|value| value.is_finite()),
            "non-finite boolean result position"
        );
        raw_positions.push(*chunk);
    }
    // Blender's exact MeshArr solver dissolves new vertices that became
    // valence-two collinear points when triangles from one input face were
    // merged back into a polygon. Manifold returns triangles, so rebuild each
    // source face's pieces and remove the same redundant points.
    let position_key =
        |p: [f32; 3]| -> [u32; 3] { p.map(|value| if value == 0.0 { 0 } else { value.to_bits() }) };
    let mut original_positions = HashMap::new();
    for (mesh_index, mesh) in std::iter::once(&base)
        .chain(prepared_ops.iter())
        .enumerate()
    {
        for (vertex_index, position) in mesh.positions.iter().enumerate() {
            original_positions
                .entry(position_key(*position))
                .or_insert((vertex_index, mesh_index));
        }
    }
    ensure!(
        output
            .tri_verts
            .iter()
            .all(|&v| (v as usize) < output_vertices),
        "boolean result vertex out of range"
    );
    let mut groups: HashMap<u32, Vec<usize>> = HashMap::new();
    for (tri_index, &face_id) in output.face_id.iter().enumerate() {
        ensure!(
            tri_index < output_tris,
            "boolean result face provenance mismatch"
        );
        groups.entry(face_id).or_default().push(tri_index);
    }
    let mut polygons: Vec<(Vec<u32>, u32)> = Vec::new();
    // The output vertex at each position, when exactly one is there.
    let mut by_position: HashMap<[u32; 3], Option<u32>> = HashMap::new();
    for (v, p) in raw_positions.iter().enumerate() {
        by_position
            .entry(position_key(*p))
            .and_modify(|slot| *slot = None)
            .or_insert(Some(v as u32));
    }
    // Input vertices come first in the solver's arena, mesh by mesh.
    let rank = |v: u32| match original_positions.get(&position_key(raw_positions[v as usize])) {
        Some(&(vertex, mesh)) => (0, mesh, vertex),
        None => (1, 0, v as usize),
    };
    let mut group_keys: Vec<u32> = groups.keys().copied().collect();
    group_keys.sort_unstable();
    let mut merged = Vec::new();
    for face_id in group_keys {
        let (source, source_face) = resolve_source(face_id, &base, &prepared_ops, &op_bases)?;
        let info = source
            .faces
            .get(source_face)
            .context("missing boolean source face")?;
        let mut list: Vec<[u32; 3]> = groups[&face_id]
            .iter()
            .map(|&t| [0, 1, 2].map(|k| output.tri_verts[t * 3 + k]))
            .collect();
        // A difference keeps the cutters' faces reversed.
        let flipped = operand.operation == Operation::Difference && !std::ptr::eq(source, &base);
        let corners: Option<Vec<u32>> = (info.corner_start..info.corner_start + info.corner_count)
            .map(|c| {
                let p = source.positions[source.corner_vertex[c as usize] as usize];
                by_position.get(&position_key(p)).copied().flatten()
            })
            .collect();
        let mut quad = None;
        // An untouched face still has the triangles the solver was given,
        // in their order and with their first corners.
        if !source.reflected
            && let Some(corners) = &corners
            && info.tri_count as usize == list.len()
        {
            let range = info.tri_start as usize..(info.tri_start + info.tri_count) as usize;
            let own: Vec<[u32; 3]> = source.triangles[range]
                .iter()
                .map(|tri| {
                    let [a, b, c] = tri
                        .corners
                        .map(|c| corners[(c - info.corner_start) as usize]);
                    if flipped { [a, c, b] } else { [a, b, c] }
                })
                .collect();
            let key = |tri: &[u32; 3]| {
                let mut sorted = *tri;
                sorted.sort_unstable();
                sorted
            };
            let produced: HashSet<[u32; 3]> = list.iter().map(key).collect();
            if own.iter().all(|tri| produced.contains(&key(tri))) {
                list = own;
                if !flipped {
                    quad = Some(corners.as_slice());
                }
            }
        }
        merged.clear();
        merge_tris_for_face(&list, quad, &raw_positions, &rank, &mut merged);
        polygons.extend(merged.drain(..).map(|poly| (poly, face_id)));
    }
    let mut dissolve = vec![false; output_vertices];
    for (v, slot) in dissolve.iter_mut().enumerate() {
        *slot = !original_positions.contains_key(&position_key(raw_positions[v]));
    }
    let mut neighbors: Vec<Option<(u32, u32)>> = vec![None; output_vertices];
    for (poly, _) in &polygons {
        let len = poly.len();
        for (i, &v) in poly.iter().enumerate() {
            let vi = v as usize;
            if !dissolve[vi] {
                continue;
            }
            let prev = poly[(i + len - 1) % len];
            let next = poly[(i + 1) % len];
            let state = neighbors[vi];
            match state {
                None => neighbors[vi] = Some((prev, next)),
                Some((p, q)) => {
                    if !((prev == p && next == q) || (prev == q && next == p)) {
                        dissolve[vi] = false;
                    }
                }
            }
        }
    }
    for v in 0..output_vertices {
        if !dissolve[v] {
            continue;
        }
        let Some((prev, next)) = neighbors[v] else {
            dissolve[v] = false;
            continue;
        };
        let a = raw_positions[prev as usize].map(f64::from);
        let b = raw_positions[v].map(f64::from);
        let c = raw_positions[next as usize].map(f64::from);
        let v1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let v2 = [c[0] - b[0], c[1] - b[1], c[2] - b[2]];
        let l1 = (v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2]).sqrt();
        let l2 = (v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2]).sqrt();
        if l1 == 0.0 || l2 == 0.0 {
            dissolve[v] = false;
            continue;
        }
        let cos = ((v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2]) / (l1 * l2)).clamp(-1.0, 1.0);
        if (cos - 1.0).abs() >= 1e-4 {
            dissolve[v] = false;
        }
    }
    for (poly, _) in &mut polygons {
        poly.retain(|&v| !dissolve[v as usize]);
    }
    polygons.retain(|(poly, _)| poly.len() >= 3);
    let mut used = vec![false; output_vertices];
    for (poly, _) in &polygons {
        for &v in poly {
            used[v as usize] = true;
        }
    }
    let mut originals = Vec::new();
    let mut created = Vec::new();
    for old in 0..output_vertices {
        if !used[old] {
            continue;
        }
        if let Some(&(local, mesh)) = original_positions.get(&position_key(raw_positions[old])) {
            originals.push((old as u32, local, mesh));
        } else {
            created.push(old as u32);
        }
    }
    originals.sort_by(|a, b| {
        a.1.cmp(&b.1)
            .then_with(|| b.2.cmp(&a.2))
            .then_with(|| a.0.cmp(&b.0))
    });
    created.sort_by(|&a, &b| {
        let pa = raw_positions[a as usize];
        let pb = raw_positions[b as usize];
        pa[0]
            .total_cmp(&pb[0])
            .then_with(|| pa[1].total_cmp(&pb[1]))
            .then_with(|| pa[2].total_cmp(&pb[2]))
    });
    let mut order: Vec<u32> = originals.into_iter().map(|(old, _, _)| old).collect();
    order.extend(created);
    let mut old_to_new = vec![u32::MAX; output_vertices];
    let mut out_positions = Vec::with_capacity(order.len());
    for (new, &old) in order.iter().enumerate() {
        old_to_new[old as usize] = new as u32;
        let p = raw_positions[old as usize];
        out_positions.push(Vec4::new(p[0], p[1], p[2], 1.0));
    }
    for (poly, _) in &mut polygons {
        for v in poly.iter_mut() {
            *v = old_to_new[*v as usize];
            ensure!(*v != u32::MAX, "boolean compacted vertex missing");
        }
    }
    let output_has_uv =
        !base.corner_uv.is_empty() || prepared_ops.iter().any(|mesh| !mesh.corner_uv.is_empty());
    let mut out_uv = if output_has_uv {
        let corners: usize = polygons.iter().map(|(poly, _)| poly.len()).sum();
        Vec::with_capacity(corners)
    } else {
        Vec::new()
    };
    let mut topology = Topology::default();
    let mut materials = Vec::with_capacity(polygons.len());
    let mut smooth = Vec::with_capacity(polygons.len());
    for (poly, face_id) in &polygons {
        let (source, source_face) = resolve_source(*face_id, &base, &prepared_ops, &op_bases)?;
        let face = source
            .faces
            .get(source_face)
            .context("missing boolean source face")?;
        topology.push(poly);
        materials.push(face.material);
        smooth.push(face.smooth);
        if output_has_uv {
            for &index in poly {
                let position = out_positions[index as usize].truncate().to_array();
                let value = source.uv_at(source_face, position)?;
                ensure!(
                    value.iter().all(|part| part.is_finite()),
                    "invalid boolean result UV"
                );
                out_uv.push(value);
            }
        }
    }
    let positions = engine.upload(&out_positions)?;
    let uvs = engine.upload::<Vec2>(&[])?;
    let materials = engine.upload(&materials)?;
    let smooth = engine.upload(&smooth)?;
    let result = Cage::from_parts(engine, positions, uvs, topology, materials, smooth)?;
    result.validate()?;
    *uv = out_uv;
    Ok(result)
}

#[cfg(test)]
pub(super) struct TestBoxResult {
    pub positions: Vec<[f32; 3]>,
    pub faces: Vec<Vec<u32>>,
}

#[cfg(test)]
pub(super) fn test_box_boolean(
    operation: u8,
    base_center: [f32; 3],
    base_half: [f32; 3],
    cutter_center: [f32; 3],
    cutter_half: [f32; 3],
) -> Result<TestBoxResult> {
    const BOX: [[u32; 4]; 6] = [
        [0, 3, 2, 1],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [1, 2, 6, 5],
        [2, 3, 7, 6],
        [3, 0, 4, 7],
    ];
    let box_points = |center: [f32; 3], half: [f32; 3]| -> Vec<[f32; 3]> {
        let mut out = Vec::with_capacity(8);
        for z in [-1., 1.] {
            for y in [-1., 1.] {
                for x in [-1., 1.] {
                    out.push([
                        center[0] + x * half[0],
                        center[1] + y * half[1],
                        center[2] + z * half[2],
                    ]);
                }
            }
        }
        // Reorder the corner scan into the shared BOX corner indexing.
        let order = [0usize, 1, 3, 2, 4, 5, 7, 6];
        order.into_iter().map(|i| out[i]).collect()
    };
    let make_mesh = |half: [f32; 3]| BlendMesh {
        positions: box_points([0.; 3], half),
        corner_verts: BOX.iter().flatten().map(|&v| v as i32).collect(),
        face_offsets: (0..=6).map(|i| i * 4).collect(),
        material_indices: vec![0; 6],
        sharp_face: vec![false; 6],
        ..Default::default()
    };
    let engine = Engine::cpu();
    let positions = box_points(base_center, base_half);
    let mut topology = Topology::default();
    for face in BOX {
        topology.push(&face);
    }
    let cage = Cage::from_parts(
        &engine,
        engine.upload(
            &positions
                .iter()
                .map(|&p| Vec4::new(p[0], p[1], p[2], 1.))
                .collect::<Vec<_>>(),
        )?,
        engine.upload::<Vec2>(&[])?,
        topology,
        engine.upload(&[0u32; 6])?,
        engine.upload(&[1u32; 6])?,
    )?;
    let operation = match operation % 3 {
        0 => Operation::Intersect,
        1 => Operation::Union,
        _ => Operation::Difference,
    };
    let operand = Operand {
        operation,
        meshes: vec![OperandMesh {
            mesh: make_mesh(cutter_half),
            matrix: Mat4::from_translation(Vec3::from_array(cutter_center)),
            reflected: false,
            material_remap: vec![0],
        }],
    };
    let mut uv = Vec::new();
    let mut remaining = usize::MAX;
    let cage = apply(&engine, &cage, &mut uv, &operand, &mut remaining)?;
    let positions = cage
        .positions
        .cpu()?
        .iter()
        .map(|p| p.truncate().to_array())
        .collect();
    let faces = cage.topology.faces().map(|face| face.to_vec()).collect();
    Ok(TestBoxResult { positions, faces })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    const FACES: [[u32; 4]; 6] = [
        [0, 3, 2, 1],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [1, 2, 6, 5],
        [2, 3, 7, 6],
        [3, 0, 4, 7],
    ];

    fn cube_vertices(half: f32) -> Vec<[f32; 3]> {
        let h = half;
        vec![
            [-h, -h, -h],
            [h, -h, -h],
            [h, h, -h],
            [-h, h, -h],
            [-h, -h, h],
            [h, -h, h],
            [h, h, h],
            [-h, h, h],
        ]
    }

    fn cube_cage(half: f32) -> Cage {
        let engine = Engine::cpu();
        let positions: Vec<Vec4> = cube_vertices(half)
            .into_iter()
            .map(|p| Vec3::from_array(p).extend(1.0))
            .collect();
        let mut topology = Topology::default();
        for face in FACES {
            topology.push(&face);
        }
        Cage::from_parts(
            &engine,
            engine.upload(&positions).unwrap(),
            engine.upload(&[]).unwrap(),
            topology,
            engine.upload(&[0u32; 6]).unwrap(),
            engine.upload(&[1u32; 6]).unwrap(),
        )
        .unwrap()
    }

    fn cube_blend_mesh(half: f32, uv: Option<[f32; 2]>, material: i32) -> BlendMesh {
        let mut corner_verts = Vec::new();
        let mut face_offsets = vec![0];
        for face in FACES {
            corner_verts.extend(face.map(|v| v as i32));
            face_offsets.push(corner_verts.len() as i32);
        }
        let uvs: Option<Arc<[[f32; 2]]>> =
            uv.map(|value| Arc::from(vec![value; corner_verts.len()]));
        BlendMesh {
            positions: cube_vertices(half),
            corner_verts,
            face_offsets,
            material_indices: vec![material; 6],
            sharp_face: vec![false; 6],
            uvs: uvs.unwrap_or_else(|| Arc::from(Vec::<[f32; 2]>::new())),
            ..Default::default()
        }
    }

    fn operand_mesh(mesh: BlendMesh, matrix: Mat4) -> OperandMesh {
        OperandMesh {
            mesh,
            matrix,
            reflected: matrix.determinant() < 0.0,
            material_remap: vec![1],
        }
    }

    fn operand(operation: Operation, meshes: Vec<OperandMesh>) -> Operand {
        Operand { operation, meshes }
    }

    fn volume(cage: &Cage) -> f64 {
        let positions = cage.positions.cpu().unwrap();
        let point = |index: u32| {
            let p = positions[index as usize];
            DVec3::new(p.x as f64, p.y as f64, p.z as f64)
        };
        let mut sum = 0.0;
        for face in cage.topology.faces() {
            let a = point(face[0]);
            for i in 1..face.len() - 1 {
                let b = point(face[i]);
                let c = point(face[i + 1]);
                sum += a.dot(b.cross(c)) / 6.0;
            }
        }
        sum
    }

    #[test]
    fn difference_union_and_intersection_with_transform_and_uv_material() -> Result<()> {
        let engine = Engine::cpu();
        let cage = cube_cage(1.0);
        let mut uv = vec![[1.0, 2.0]; 24];
        let mut budget = 2_000_000;
        let cut = operand(
            Operation::Difference,
            vec![operand_mesh(
                cube_blend_mesh(0.25, Some([7.0, 8.0]), 0),
                Mat4::IDENTITY,
            )],
        );
        let result = apply(&engine, &cage, &mut uv, &cut, &mut budget)?;
        assert!((volume(&result) - (8.0 - 0.125)).abs() < 1e-4);
        assert_eq!(uv.len(), result.topology.indices.len());
        let materials = result.materials.cpu()?;
        assert!(materials.contains(&1));
        for (face_index, face) in result.topology.faces().enumerate() {
            let material = materials[face_index];
            let start = result.topology.face_offsets[face_index] as usize;
            for corner in 0..face.len() {
                let value = uv[start + corner];
                let expected = if material == 1 {
                    [7.0, 8.0]
                } else {
                    [1.0, 2.0]
                };
                assert!((value[0] - expected[0]).abs() < 1e-4);
                assert!((value[1] - expected[1]).abs() < 1e-4);
            }
        }

        let moved = || {
            operand(
                Operation::Union,
                vec![operand_mesh(
                    cube_blend_mesh(1.0, None, 0),
                    Mat4::from_translation(Vec3::new(1.0, 0.0, 0.0)),
                )],
            )
        };
        let mut uv = Vec::new();
        let mut budget = 2_000_000;
        let union = apply(&engine, &cage, &mut uv, &moved(), &mut budget)?;
        assert!((volume(&union) - 12.0).abs() < 1e-4);
        assert!(uv.is_empty());

        let mut uv = Vec::new();
        let mut budget = 2_000_000;
        let mut intersect_operand = moved();
        intersect_operand.operation = Operation::Intersect;
        let intersection = apply(&engine, &cage, &mut uv, &intersect_operand, &mut budget)?;
        assert!((volume(&intersection) - 4.0).abs() < 1e-4);
        Ok(())
    }

    #[test]
    fn reflected_operand_keeps_outward_winding() -> Result<()> {
        let engine = Engine::cpu();
        let cage = cube_cage(1.0);
        let matrix = Mat4::from_translation(Vec3::new(1.0, 0.0, 0.0))
            * Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0));
        let op = operand(
            Operation::Intersect,
            vec![operand_mesh(cube_blend_mesh(1.0, None, 0), matrix)],
        );
        let mut uv = Vec::new();
        let mut budget = 2_000_000;
        let result = apply(&engine, &cage, &mut uv, &op, &mut budget)?;
        assert!(budget < 2_000_000);
        assert!((volume(&result) - 4.0).abs() < 1e-4);
        Ok(())
    }

    #[test]
    fn empty_and_non_manifold_operands_and_budget() -> Result<()> {
        let engine = Engine::cpu();
        let cage = cube_cage(1.0);
        let mut uv = vec![[0.0; 2]; 24];
        let empty = operand(
            Operation::Intersect,
            vec![operand_mesh(BlendMesh::default(), Mat4::IDENTITY)],
        );
        let mut budget = 2_000_000;
        let result = apply(&engine, &cage, &mut uv, &empty, &mut budget)?;
        assert_eq!(result.vertex_count(), 0);
        assert_eq!(result.topology.face_count(), 0);
        assert!(uv.is_empty());

        let mut open = cube_blend_mesh(0.5, None, 0);
        open.corner_verts.truncate(open.corner_verts.len() - 4);
        open.face_offsets.pop();
        let bad = operand(
            Operation::Difference,
            vec![operand_mesh(open, Mat4::IDENTITY)],
        );
        let mut uv = Vec::new();
        let mut budget = 2_000_000;
        assert!(apply(&engine, &cage, &mut uv, &bad, &mut budget).is_err());

        let mut uv = Vec::new();
        let mut budget = 0;
        let cut = operand(
            Operation::Difference,
            vec![operand_mesh(cube_blend_mesh(0.25, None, 0), Mat4::IDENTITY)],
        );
        assert!(apply(&engine, &cage, &mut uv, &cut, &mut budget).is_err());
        assert_eq!(budget, 0);
        Ok(())
    }

    #[test]
    fn material_remap_matches_blender_index_rules() {
        let slot = |material| MaterialSlot {
            index: 0,
            material,
            name: String::new(),
            linked_to_object: false,
        };
        let target = vec![slot(10), slot(20)];
        assert_eq!(material_remap(&target, &[slot(20)], true), vec![1]);
        assert_eq!(material_remap(&target, &[slot(30)], true), vec![0]);
        assert_eq!(
            material_remap(&target, &[slot(20), slot(10), slot(30)], true),
            vec![1, 0, 0]
        );
        assert_eq!(material_remap(&[], &[slot(10)], true), vec![0]);
    }

    fn row_translation(x: f32, y: f32, z: f32) -> [[f32; 4]; 4] {
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [x, y, z, 1.0],
        ]
    }

    fn row_rotation_z(quarter_turns: i32) -> [[f32; 4]; 4] {
        match quarter_turns.rem_euclid(4) {
            0 => [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            1 => [
                [0.0, 1.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            2 => [
                [-1.0, 0.0, 0.0, 0.0],
                [0.0, -1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            _ => [
                [0.0, -1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    fn row_scale(x: f32, y: f32, z: f32) -> [[f32; 4]; 4] {
        [
            [x, 0.0, 0.0, 0.0],
            [0.0, y, 0.0, 0.0],
            [0.0, 0.0, z, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    }

    #[test]
    fn relative_transform_matches_blender_row_matrices_and_reflection() -> Result<()> {
        use ba_data_abi::blend::scene::mat4_mul;
        let target = mat4_mul(
            &row_scale(2.0, 1.0, 1.0),
            &mat4_mul(&row_rotation_z(1), &row_translation(10.0, 0.0, 0.0)),
        );
        let operand = mat4_mul(
            &row_scale(1.0, 3.0, 1.0),
            &mat4_mul(&row_rotation_z(1), &row_translation(0.0, 5.0, 0.0)),
        );
        let (matrix, reflected) = relative_transform(&target, &operand)?;
        assert!(!reflected);
        let transformed = matrix.transform_point3(Vec3::new(1.0, 0.0, 0.0));
        assert!(transformed.abs_diff_eq(Vec3::new(3.0, 10.0, 0.0), 1e-5));

        let mirrored = mat4_mul(&row_scale(-1.0, 1.0, 1.0), &row_translation(0.0, 5.0, 0.0));
        let (_, reflected) = relative_transform(&target, &mirrored)?;
        assert!(reflected);
        assert!(relative_transform(&row_scale(1.0, 0.0, 1.0), &operand).is_err());
        Ok(())
    }

    #[test]
    fn real_object_boolean_decodes_and_cuts_closed_solid() -> Result<()> {
        let bytes = include_bytes!("../../tests/fixtures/eval/track4.blend");
        let file = Blend::parse(bytes)?;
        let hollow = file.objects().find(|o| o.name == "Hollow").unwrap();
        let modifier = hollow
            .modifiers
            .iter()
            .find(|m| m.kind == "BOOLEAN")
            .unwrap();
        let mut remaining = 1_000_000;
        let operand = decode(&file, &hollow, modifier, &mut remaining)?;
        assert_eq!(operand.operation, Operation::Difference);
        assert_eq!(operand.meshes.len(), 1);
        assert!(remaining < 1_000_000);
        assert!(!operand.meshes[0].reflected);

        let engine = Engine::cpu();
        let source = file.mesh(hollow.data)?;
        let positions: Vec<Vec4> = source
            .positions
            .iter()
            .map(|p| Vec3::from_array(*p).extend(1.0))
            .collect();
        let mut topology = Topology::default();
        for face in 0..source.face_count() {
            let verts = source.face_verts(face).context("boolean source face")?;
            let face: Vec<u32> = verts.iter().map(|&v| v as u32).collect();
            topology.push(&face);
        }
        let cage = Cage::from_parts(
            &engine,
            engine.upload(&positions)?,
            engine.upload(&[])?,
            topology,
            engine.upload(&vec![0u32; source.face_count()])?,
            engine.upload(&vec![1u32; source.face_count()])?,
        )?;
        let mut uv = source.uvs.to_vec();
        let mut budget = 2_000_000;
        let result = apply(&engine, &cage, &mut uv, &operand, &mut budget)?;
        assert!((volume(&result) - 7.875).abs() < 1e-4);
        assert_eq!(uv.len(), result.topology.indices.len());
        Ok(())
    }

    #[test]
    fn collection_reports_non_mesh_and_missing() -> Result<()> {
        let bytes = include_bytes!("../../tests/fixtures/eval/track4.blend");
        let file = Blend::parse(bytes)?;
        let scene = file.ids("SC").next().context("scene")?;
        let collection = scene.ptr("master_collection");
        assert!(collection != 0);
        let copies = file
            .objects()
            .find(|o| o.name == "Copies")
            .context("Copies")?
            .old;
        let err = cutters::collection(&file, collection, copies)
            .unwrap_err()
            .to_string();
        assert!(err.contains("non-mesh"), "{err}");
        assert!(cutters::collection(&file, 0, 0).is_err());
        Ok(())
    }

    #[test]
    fn out_of_range_material_index_clamps_to_zero() -> Result<()> {
        let mut mesh = cube_blend_mesh(0.25, None, 5);
        let prepared = prepare_operand(&operand_mesh(mesh.clone(), Mat4::IDENTITY))?;
        assert!(prepared.faces.iter().all(|face| face.material == 0));
        mesh.material_indices.fill(-1);
        let prepared = prepare_operand(&operand_mesh(mesh.clone(), Mat4::IDENTITY))?;
        assert!(prepared.faces.iter().all(|face| face.material == 0));
        mesh.material_indices.fill(0);
        let prepared = prepare_operand(&operand_mesh(mesh, Mat4::IDENTITY))?;
        assert!(prepared.faces.iter().all(|face| face.material == 1));
        Ok(())
    }

    #[test]
    fn decode_rejects_non_boolean_modifier() -> Result<()> {
        let bytes = include_bytes!("../../tests/fixtures/eval/eval.blend");
        let blend = Blend::parse(bytes)?;
        let objects: Vec<_> = blend.objects().collect();
        let copies = objects.iter().find(|o| o.name == "Copies").unwrap();
        let array = &copies.modifiers[0];
        let mut remaining = 1000;
        assert!(decode(&blend, copies, array, &mut remaining).is_err());
        assert_eq!(remaining, 1000);
        Ok(())
    }
}
