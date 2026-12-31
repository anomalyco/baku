//! Use the production blend bridge for evaluated transforms, rigs, constraints,
//! shape keys, polygon modifiers, geometry nodes and material graphs. The
//! sidecar owns the parsed document; the store receives the same evaluation.
use super::{NativeEngine, Result, ShimError};
use crate::blend_bridge::{self, BlendSidecar};
use anyhow::{anyhow, bail, ensure};
use ba_geonodes_gpu::{Engine, Modifier, NodeGraph};
use ba_data_abi::scene_graph::{Id, Mesh as BsgMesh, NULL, Scene, Snapshot};
use std::{collections::BTreeSet, path::Path, sync::Arc};

/// The bridge accepts paths. Relative assets resolve against the document
/// directory, as authored; the stream is parsed in memory without a
/// temporary file.
pub(super) fn lower(bytes: &[u8], path: &Path) -> Result<(Arc<BlendSidecar>, Arc<Snapshot>)> {
    lower_in_memory(bytes, path, None, None, None)
}
thread_local! {
    static BSG_LOWER_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Number of `.blend` -> `BSG1` lowerings performed on the current thread.
pub fn bsg_lower_calls() -> u64 {
    BSG_LOWER_CALLS.with(std::cell::Cell::get)
}

pub(super) fn lower_in_memory(
    bytes: &[u8],
    path: &Path,
    namespace: Option<Id>,
    document_id: Option<Id>,
    cache: Option<&blend_bridge::EvalCache>,
) -> Result<(Arc<BlendSidecar>, Arc<Snapshot>)> {
    BSG_LOWER_CALLS.with(|c| c.set(c.get() + 1));
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let loaded = blend_bridge::load_blend_bytes_cached(bytes, dir, namespace, document_id, cache)?;
    let snapshot = Arc::clone(loaded.sidecar.original());
    Ok((Arc::new(loaded.sidecar), snapshot))
}

pub(super) fn lower_blend_rev(
    blend: ba_data_abi::blend::Blend<'static>,
    path: &Path,
    namespace: Option<Id>,
    document_id: Option<Id>,
    cache: Option<&blend_bridge::EvalCache>,
    authored_rev: Option<u64>,
) -> Result<(Arc<BlendSidecar>, Arc<Snapshot>)> {
    BSG_LOWER_CALLS.with(|c| c.set(c.get() + 1));
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let loaded = blend_bridge::load_blend_cached_rev(
        blend,
        dir,
        namespace,
        document_id,
        cache,
        authored_rev,
    )?;
    let snapshot = Arc::clone(loaded.sidecar.original());
    Ok((Arc::new(loaded.sidecar), snapshot))
}

pub(super) fn lower_existing_sidecar_rev(
    sidecar: &BlendSidecar,
    path: &Path,
    cache: Option<&blend_bridge::EvalCache>,
    authored_rev: Option<u64>,
) -> Result<(Arc<BlendSidecar>, Arc<Snapshot>)> {
    BSG_LOWER_CALLS.with(|c| c.set(c.get() + 1));
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let (snapshot, warnings, polygons) =
        blend_bridge::lower_existing_blend_cached_with_polygons_rev(
            sidecar.blend(),
            dir,
            sidecar.namespace(),
            sidecar.document_id(),
            cache,
            authored_rev,
        )?;
    Ok((
        Arc::new(
            sidecar
                .with_original_and_polygons(Arc::clone(&snapshot), warnings, polygons)
                .with_dir(dir),
        ),
        snapshot,
    ))
}

fn snapshot_name(snapshot: &Snapshot, name: ba_data_abi::scene_graph::H) -> String {
    snapshot
        .bytes(name)
        .and_then(|bytes| crate::scene::decode_string(bytes, "entity name").ok())
        .unwrap_or_default()
}

/// One evaluated object geometry read from an immutable BSG1 snapshot.
#[derive(Clone, Debug)]
pub struct EvaluatedMesh {
    pub entity: Id,
    pub name: String,
    pub geometry: Id,
    pub visibility: u32,
    pub flags: u32,
    pub transform: ba_data_abi::scene_graph::Affine,
    pub positions: Vec<[f32; 3]>,
    pub triangles: Vec<[u32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub corner_normals: bool,
    pub uvs: Vec<[f32; 2]>,
    pub tri_material: Vec<u32>,
    pub tri_flags: Vec<u8>,
    pub slots: Vec<Id>,
}

fn pointcloud_evaluated_mesh(
    snapshot: &Snapshot,
    record: &ba_data_abi::scene_graph::Entity,
) -> Option<EvaluatedMesh> {
    use crate::blend_bridge::pointcloud_instances::decode_bapcld02;

    let root = snapshot.root_record();
    let cloud = crate::scene::ids(snapshot, root.assets)
        .filter_map(|id| snapshot.asset(id))
        .filter_map(decode_bapcld02)
        .find(|cloud| cloud.entity == record.id)?;
    let rows = cloud.points_le.as_chunks::<16>().0;
    let active = rows
        .iter()
        .filter(|row| f32::from_le_bytes(row[12..16].try_into().unwrap()) > 0.0)
        .count();
    let mut positions = Vec::with_capacity(active.checked_mul(6)?);
    let mut triangles = Vec::with_capacity(active.checked_mul(8)?);
    for row in rows {
        let x = f32::from_le_bytes(row[0..4].try_into().unwrap());
        let y = f32::from_le_bytes(row[4..8].try_into().unwrap());
        let z = f32::from_le_bytes(row[8..12].try_into().unwrap());
        let radius = f32::from_le_bytes(row[12..16].try_into().unwrap());
        if radius <= 0.0 {
            continue;
        }
        let base = u32::try_from(positions.len()).ok()?;
        positions.extend_from_slice(&[
            [x + radius, y, z],
            [x - radius, y, z],
            [x, y + radius, z],
            [x, y - radius, z],
            [x, y, z + radius],
            [x, y, z - radius],
        ]);
        for [a, b, c] in [
            [0u32, 2, 4],
            [2, 1, 4],
            [1, 3, 4],
            [3, 0, 4],
            [2, 0, 5],
            [1, 2, 5],
            [3, 1, 5],
            [0, 3, 5],
        ] {
            triangles.push([
                base.checked_add(a)?,
                base.checked_add(b)?,
                base.checked_add(c)?,
            ]);
        }
    }
    if positions.is_empty() {
        return None;
    }
    let mut normals = vec![[0.0f32; 3]; positions.len()];
    for triangle in &triangles {
        let a = positions[usize::try_from(triangle[0]).ok()?];
        let b = positions[usize::try_from(triangle[1]).ok()?];
        let c = positions[usize::try_from(triangle[2]).ok()?];
        let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let normal = [
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        ];
        if normal.iter().all(|value| value.is_finite()) {
            for &index in triangle {
                let sum = &mut normals[usize::try_from(index).ok()?];
                sum[0] += normal[0];
                sum[1] += normal[1];
                sum[2] += normal[2];
            }
        }
    }
    for normal in &mut normals {
        let length = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
        if length.is_finite() && length > 1e-20 {
            for value in normal.iter_mut() {
                *value /= length;
            }
        } else {
            *normal = [0.0, 0.0, 1.0];
        }
    }
    let tri_count = triangles.len();
    Some(EvaluatedMesh {
        entity: record.id,
        name: snapshot_name(snapshot, record.name),
        geometry: record.geometry,
        visibility: record.visibility,
        flags: record.flags,
        transform: record.transform,
        positions,
        triangles,
        normals,
        corner_normals: false,
        uvs: Vec::new(),
        tri_material: vec![0; tri_count],
        tri_flags: vec![0; tri_count],
        slots: vec![cloud.material],
    })
}

fn evaluated_mesh_inner(snapshot: &Snapshot, entity: Id) -> anyhow::Result<EvaluatedMesh> {
    let record = snapshot
        .entity(entity)
        .ok_or_else(|| anyhow!("missing evaluated entity"))?;
    if record.geometry == [0; 16]
        && let Some(mesh) = pointcloud_evaluated_mesh(snapshot, &record)
    {
        return Ok(mesh);
    }
    ensure!(
        record.geometry != [0; 16],
        "entity has no evaluated mesh geometry"
    );
    let view = snapshot
        .mesh_view(record.geometry)
        .ok_or_else(|| anyhow!("missing evaluated mesh"))?;
    let vectors = |rows: &[[u8; 12]]| {
        rows.iter()
            .map(|row| {
                row.as_chunks::<4>()
                    .0
                    .first_chunk::<3>()
                    .unwrap()
                    .map(f32::from_le_bytes)
            })
            .collect()
    };
    Ok(EvaluatedMesh {
        entity: record.id,
        name: snapshot_name(snapshot, record.name),
        geometry: record.geometry,
        visibility: record.visibility,
        flags: record.flags,
        transform: record.transform,
        positions: vectors(view.positions),
        triangles: view
            .indices
            .iter()
            .map(|row| {
                row.as_chunks::<4>()
                    .0
                    .first_chunk::<3>()
                    .unwrap()
                    .map(u32::from_le_bytes)
            })
            .collect(),
        normals: vectors(view.normals.unwrap_or_default()),
        corner_normals: view.record.flags & 1 != 0,
        uvs: view
            .uv
            .unwrap_or_default()
            .iter()
            .map(|row| {
                row.as_chunks::<4>()
                    .0
                    .first_chunk::<2>()
                    .unwrap()
                    .map(f32::from_le_bytes)
            })
            .collect(),
        tri_material: view
            .tri_material
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect(),
        tri_flags: view.tri_flags.to_vec(),
        slots: view.slots.to_vec(),
    })
}
/// Read the evaluated mesh attached to one entity.
pub fn evaluated_mesh(snapshot: &Snapshot, entity: Id) -> Result<EvaluatedMesh> {
    evaluated_mesh_inner(snapshot, entity).map_err(ShimError::from)
}

impl NativeEngine {
    /// Evaluate a mesh object's active modifier stack and return its evaluated
    /// polygon mesh (preserving quads/ngons and attributes before triangulation).
    /// Evaluate world matrices for `targets` at each frame in `frames` directly
    /// from the document's animation channels, drivers, parent chains,
    /// constraints, and referenced armature poses — without flushing the
    /// document, building a BSG1 snapshot, or evaluating unrelated actors.
    pub fn sample_world_matrices(
        &self,
        targets: &[super::Handle],
        frames: &[f32],
    ) -> Result<Vec<Option<Vec<glam::Mat4>>>> {
        let mut olds = Vec::with_capacity(targets.len());
        for &handle in targets {
            let value = self.value(handle)?;
            if value.ty() != "Object" {
                return Err(ShimError::invalid("expected an Object"));
            }
            olds.push(handle.old());
        }
        let dir = self
            .doc
            .path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        Ok(blend_bridge::sample_object_world_matrices(
            self.document(),
            dir,
            &olds,
            frames,
        ))
    }

    pub fn evaluated_polygon_mesh(
        &self,
        object: super::Handle,
    ) -> Result<Option<ba_data_abi::blend::mesh::Mesh>> {
        Ok(self.polygon_mesh_of(object, None)?.ok())
    }

    /// Like [`Self::evaluated_polygon_mesh`], evaluated at `frame` without
    /// mutating the engine's current frame or flushing a BSG1 snapshot.
    pub fn evaluated_polygon_mesh_at(
        &self,
        object: super::Handle,
        frame: f32,
    ) -> Result<Option<ba_data_abi::blend::mesh::Mesh>> {
        Ok(self.polygon_mesh_of(object, Some(frame))?.ok())
    }

    /// Batch-sample shape-keyed local vertex positions for a modifier-free mesh
    /// object across `frames`, avoiding per-frame full-scene rig evaluation.
    pub fn sample_shape_key_positions(
        &self,
        object: super::Handle,
        frames: &[f32],
    ) -> Result<Option<Vec<Vec<[f32; 3]>>>> {
        let value = self.value(object)?;
        if value.ty() != "Object" || value.int("type") != 1 {
            return Err(ShimError::invalid("expected a mesh object"));
        }
        Ok(blend_bridge::sample_shape_key_positions(self.document(), object.old(), frames).ok())
    }

    /// [`Self::evaluated_polygon_mesh`], or the reason why its modifiers leave none.
    pub fn require_polygon_mesh(&self, object: super::Handle) -> Result<ba_data_abi::blend::mesh::Mesh> {
        self.polygon_mesh_of(object, None)?
            .map_err(|error| ShimError::invalid(format!("{error:#}")))
    }

    fn polygon_mesh_of(
        &self,
        object: super::Handle,
        frame: Option<f32>,
    ) -> Result<anyhow::Result<ba_data_abi::blend::mesh::Mesh>> {
        let value = self.value(object)?;
        if value.ty() != "Object" || value.int("type") != 1 {
            return Err(ShimError::invalid("expected a mesh object"));
        }
        let dir = self
            .doc
            .path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        Ok(blend_bridge::evaluate_polygon_mesh_at(
            self.document(),
            dir,
            object.old(),
            frame,
        ))
    }
}

/// Read every evaluated mesh entity in stable snapshot order.
pub fn evaluated_meshes(snapshot: &Snapshot) -> Result<Vec<EvaluatedMesh>> {
    (|| -> anyhow::Result<Vec<EvaluatedMesh>> {
        let mut out = Vec::new();
        for entity in crate::scene::entities(snapshot) {
            if entity.geometry != [0; 16] && snapshot.mesh(entity.geometry).is_some() {
                out.push(evaluated_mesh_inner(snapshot, entity.id)?);
            }
        }
        Ok(out)
    })()
    .map_err(ShimError::from)
}

/// Read one evaluated mesh by object name.
pub fn evaluated_mesh_named(snapshot: &Snapshot, name: &str) -> Result<EvaluatedMesh> {
    let entity = crate::scene::entities(snapshot)
        .find(|entity| snapshot_name(snapshot, entity.name) == name)
        .ok_or_else(|| ShimError::missing(format!("mesh object {name:?}")))?
        .id;
    evaluated_mesh(snapshot, entity)
}

/// Geometry-node modifier stack input for one pinned BSG1 entity. This is
/// the typed bridge to [`crate::geonodes_bridge::evaluate_stack`].
pub fn evaluate_mesh_stack(
    snapshot: &Snapshot,
    entity: Id,
    engine: &Engine,
    stack: &[Modifier],
) -> Result<Snapshot> {
    (|| -> anyhow::Result<Snapshot> {
        let base = snapshot.revision();
        let store = crate::SceneStore::new(snapshot.clone());
        let receipt = crate::geonodes_bridge::evaluate_stack(&store, base, entity, engine, stack)?;
        Ok((*store
            .pin(receipt.revision)
            .ok_or_else(|| anyhow!("missing graph revision"))?)
        .clone())
    })()
    .map_err(ShimError::from)
}

/// Geometry-node graph evaluation on one pinned entity.
pub fn evaluate_mesh_graph<F>(
    snapshot: &Snapshot,
    entity: Id,
    engine: &Engine,
    build: F,
) -> Result<Snapshot>
where
    F: FnOnce(ba_geonodes_gpu::Mesh) -> NodeGraph,
{
    (|| -> anyhow::Result<Snapshot> {
        let base = snapshot.revision();
        let store = crate::SceneStore::new(snapshot.clone());
        let receipt = crate::geonodes_bridge::evaluate_graph(&store, base, entity, engine, build)?;
        Ok((*store
            .pin(receipt.revision)
            .ok_or_else(|| anyhow!("missing graph revision"))?)
        .clone())
    })()
    .map_err(ShimError::from)
}

/// Fallible graph construction for resident batch inputs.
pub fn try_evaluate_mesh_graph<F>(
    snapshot: &Snapshot,
    entity: Id,
    engine: &Engine,
    build: F,
) -> Result<Snapshot>
where
    F: FnOnce(ba_geonodes_gpu::Mesh) -> anyhow::Result<NodeGraph>,
{
    (|| -> anyhow::Result<Snapshot> {
        let base = snapshot.revision();
        let store = crate::SceneStore::new(snapshot.clone());
        let receipt =
            crate::geonodes_bridge::try_evaluate_graph(&store, base, entity, engine, build)?;
        Ok((*store
            .pin(receipt.revision)
            .ok_or_else(|| anyhow!("missing graph revision"))?)
        .clone())
    })()
    .map_err(ShimError::from)
}

/// Triangle mesh passed to an external GPU stack evaluator.
///
/// This mirrors the input of `ba-eval-gpu::evaluate` without adding that
/// crate as a `ba-core` dependency. Hosts can adapt their
/// `ba_eval_gpu::Mesh` to this type and the result back through
/// [`GpuMeshOutput::to_bsg`].
#[derive(Clone, Debug, PartialEq)]
pub struct GpuMesh {
    pub positions: Vec<[f32; 3]>,
    pub faces: Vec<Vec<u32>>,
    pub edges: Vec<[u32; 2]>,
}

impl GpuMesh {
    /// Extract the triangle domain. Seam splits are kept as vertices, so
    /// corner UVs and normals survive when the stack preserves topology.
    pub fn from_bsg(mesh: &BsgMesh) -> Result<Self> {
        (|| -> anyhow::Result<Self> {
            ensure!(
                !mesh.positions.is_empty(),
                "evaluated mesh has no vertices for GPU stack"
            );
            ensure!(
                mesh.positions
                    .iter()
                    .flatten()
                    .all(|value| value.is_finite()),
                "non-finite mesh position"
            );
            let count = mesh.positions.len();
            let mut edges = BTreeSet::new();
            let mut faces = Vec::with_capacity(mesh.indices.len());
            for triangle in &mesh.indices {
                for &index in triangle {
                    ensure!(
                        (index as usize) < count,
                        "mesh index out of range for GPU stack"
                    );
                }
                let [a, b, c] = *triangle;
                ensure!(
                    a != b && b != c && c != a,
                    "degenerate triangle for GPU stack"
                );
                edges.insert((a.min(b), a.max(b)));
                edges.insert((b.min(c), b.max(c)));
                edges.insert((c.min(a), c.max(a)));
                faces.push(vec![a, b, c]);
            }
            Ok(Self {
                positions: mesh.positions.clone(),
                faces,
                edges: edges.into_iter().map(|(a, b)| [a, b]).collect(),
            })
        })()
        .map_err(ShimError::from)
    }
}

/// Output of an external GPU stack evaluator (for example `ba-eval-gpu`).
#[derive(Clone, Debug, PartialEq)]
pub struct GpuMeshOutput {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub faces: Vec<Vec<u32>>,
    pub adapter: String,
}

impl GpuMeshOutput {
    /// Convert the result back into a BSG1 mesh. Corner attributes and
    /// material assignment are preserved only when topology is unchanged;
    /// a changed topology receives fresh triangle flags/material zero.
    pub fn to_bsg(&self, source: &BsgMesh) -> Result<BsgMesh> {
        (|| -> anyhow::Result<BsgMesh> {
            let count = self.positions.len();
            ensure!(count > 0, "evaluated mesh has no vertices");
            ensure!(
                self.positions
                    .iter()
                    .flatten()
                    .all(|value| value.is_finite()),
                "non-finite evaluated mesh position"
            );
            let mut indices = Vec::new();
            for face in &self.faces {
                ensure!(
                    face.len() >= 3,
                    "evaluated face has fewer than three vertices"
                );
                for &index in face {
                    ensure!(
                        (index as usize) < count,
                        "evaluated mesh index out of range"
                    );
                }
                for pair in face[1..].windows(2) {
                    let tri = [face[0], pair[0], pair[1]];
                    if tri[0] != tri[1] && tri[1] != tri[2] && tri[0] != tri[2] {
                        indices.push(tri);
                    }
                }
            }
            let (normals, corner_normals) = if self.normals.is_empty() {
                (Vec::new(), false)
            } else if self.normals.len() == count {
                ensure!(
                    self.normals.iter().flatten().all(|value| value.is_finite()),
                    "non-finite evaluated mesh normal"
                );
                (self.normals.clone(), false)
            } else if self.normals.len() == indices.len() * 3 {
                ensure!(
                    self.normals.iter().flatten().all(|value| value.is_finite()),
                    "non-finite evaluated mesh normal"
                );
                (self.normals.clone(), true)
            } else {
                bail!(
                    "evaluated normal count {} matches neither vertices {count} nor corners {}",
                    self.normals.len(),
                    indices.len() * 3
                );
            };
            let same_topology = indices == source.indices && count == source.positions.len();
            let (uv, tri_material, tri_flags, attrs, author_topology, deform) = if same_topology {
                (
                    source.uv.clone(),
                    source.tri_material.clone(),
                    source.tri_flags.clone(),
                    source.attrs.clone(),
                    source.author_topology,
                    source.deform,
                )
            } else {
                let triangles = indices.len();
                (
                    // A textured slot requires a UV stream. The bridge has
                    // already supplied one on the source where that applies.
                    vec![
                        [0.; 2];
                        if source.uv.is_empty() {
                            0
                        } else {
                            triangles * 3
                        }
                    ],
                    vec![0; triangles],
                    vec![0; triangles],
                    Vec::new(),
                    NULL,
                    NULL,
                )
            };
            Ok(BsgMesh {
                positions: self.positions.clone(),
                indices,
                normals,
                corner_normals,
                uv,
                tri_material,
                tri_flags,
                attrs,
                slots: source.slots.clone(),
                author_topology,
                deform,
            })
        })()
        .map_err(ShimError::from)
    }
}

/// Adapter for hosts using `ba-eval-gpu`. The
/// closure blanket below also lets tests and callers pass a local evaluator
/// without defining a named type.
pub trait GpuStackEvaluator {
    fn evaluate(&self, mesh: &GpuMesh, frame: i32) -> Result<GpuMeshOutput>;
}

impl<F> GpuStackEvaluator for F
where
    F: Fn(&GpuMesh, i32) -> Result<GpuMeshOutput>,
{
    fn evaluate(&self, mesh: &GpuMesh, frame: i32) -> Result<GpuMeshOutput> {
        self(mesh, frame)
    }
}

/// Evaluate one entity through an external GPU stack hook (for example the
/// `ba_eval_gpu` modifier stack used by spatial/bake commands) and publish a
/// derived snapshot. The input snapshot is not modified.
pub fn evaluate_mesh_with_hook(
    snapshot: &Snapshot,
    entity: Id,
    hook: &dyn GpuStackEvaluator,
    frame: i32,
) -> Result<Snapshot> {
    (|| -> anyhow::Result<Snapshot> {
        let base = snapshot.revision();
        let store = crate::SceneStore::new(snapshot.clone());
        let mut scene = crate::scene::rebuild(snapshot)?;
        let (geometry_id, original) = {
            let record = scene
                .entities
                .get(&entity)
                .ok_or_else(|| anyhow!("missing entity for GPU stack"))?;
            ensure!(record.geometry != [0; 16], "entity has no mesh geometry");
            let mesh = scene
                .meshes
                .get(&record.geometry)
                .cloned()
                .ok_or_else(|| anyhow!("missing mesh geometry"))?;
            (record.geometry, mesh)
        };
        let input = GpuMesh::from_bsg(&original)?;
        let output = hook.evaluate(&input, frame).map_err(anyhow::Error::from)?;
        let mut evaluated = output.to_bsg(&original)?;
        ensure!(
            output.faces.is_empty() || !evaluated.indices.is_empty(),
            "evaluated mesh has only degenerate faces"
        );
        // The worker requires a UV stream for every textured slot, whether
        // the mesh binds the material or an entity overrides it.
        let overrides: Vec<Id> = scene
            .entities
            .values()
            .filter(|user| user.geometry == geometry_id)
            .filter_map(|user| scene.resources.bytes(user.override_slots))
            .flat_map(|ids| ids.as_chunks::<16>().0.iter().copied())
            .collect();
        if evaluated.uv.is_empty()
            && evaluated.slots.iter().chain(&overrides).any(|slot| {
                scene.materials.get(slot).is_some_and(|material| {
                    material
                        .nodes
                        .values()
                        .any(|n| matches!(n.ty, "image_texture" | "normal_map"))
                        || material.links.iter().any(|link| link.out == "UV")
                })
            })
        {
            evaluated.uv.resize(evaluated.indices.len() * 3, [0.; 2]);
        }
        let shared = scene
            .entities
            .values()
            .any(|candidate| candidate.id != entity && candidate.geometry == geometry_id);
        if shared {
            let new_id = derived_id(&scene, base, entity, geometry_id, b"gpu-stack")?;
            scene.meshes.insert(new_id, evaluated);
            if let Some(record) = scene.entities.get_mut(&entity) {
                record.geometry = new_id;
            }
        } else {
            scene.meshes.insert(geometry_id, evaluated);
        }
        let next = scene.build()?;
        let receipt = store.publish(base, "dom.gpu.eval", next)?;
        Ok((*store
            .pin(receipt.revision)
            .ok_or_else(|| anyhow!("missing graph revision"))?)
        .clone())
    })()
    .map_err(ShimError::from)
}

fn scene_uses_id(scene: &Scene, id: Id) -> bool {
    scene.entities.contains_key(&id)
        || scene.meshes.contains_key(&id)
        || scene.materials.contains_key(&id)
        || scene.cameras.contains_key(&id)
        || scene.lights.contains_key(&id)
        || scene.cameras.values().any(|camera| camera.entity == id)
        || scene.lights.values().any(|light| light.entity == id)
        || scene.assets.0.contains_key(&id)
}

fn derived_id(
    scene: &Scene,
    base: u64,
    entity: Id,
    geometry: Id,
    tag: &[u8],
) -> anyhow::Result<Id> {
    for attempt in 0u64..1024 {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"ba-core/dom/eval/v1\0");
        hasher.update(tag);
        hasher.update(&base.to_le_bytes());
        hasher.update(&entity);
        hasher.update(&geometry);
        hasher.update(&attempt.to_le_bytes());
        let digest = hasher.finalize();
        let mut id = [0u8; 16];
        id.copy_from_slice(&digest.as_bytes()[..16]);
        if id != [0; 16] && !scene_uses_id(scene, id) {
            return Ok(id);
        }
    }
    bail!("unable to allocate a unique derived mesh identifier")
}

impl NativeEngine {
    /// Evaluate the current document at the current frame without publishing
    /// it into the engine's store.
    pub fn evaluate_current(&self) -> Result<Snapshot> {
        Ok((*self.doc.reevaluated()?.graph).clone())
    }

    /// Evaluated mesh for one BSG1 entity in the current snapshot.
    pub fn evaluated_mesh(&self, entity: Id) -> Result<EvaluatedMesh> {
        evaluated_mesh(&self.snapshot(), entity)
    }

    /// All evaluated mesh entities in the current snapshot.
    pub fn evaluated_meshes(&self) -> Result<Vec<EvaluatedMesh>> {
        evaluated_meshes(&self.snapshot())
    }

    /// Evaluated mesh by Blender object name.
    pub fn evaluated_mesh_named(&self, name: &str) -> Result<EvaluatedMesh> {
        evaluated_mesh_named(&self.snapshot(), name)
    }

    /// Evaluate a `ba-geonodes-gpu` modifier stack on an entity of the
    /// current snapshot and return the derived snapshot.
    pub fn evaluate_mesh_stack(
        &self,
        entity: Id,
        engine: &Engine,
        stack: &[Modifier],
    ) -> Result<Snapshot> {
        evaluate_mesh_stack(&self.snapshot(), entity, engine, stack)
    }

    /// Evaluate a geometry-node graph on an entity of the current snapshot.
    pub fn evaluate_mesh_graph<F>(&self, entity: Id, engine: &Engine, build: F) -> Result<Snapshot>
    where
        F: FnOnce(ba_geonodes_gpu::Mesh) -> NodeGraph,
    {
        evaluate_mesh_graph(&self.snapshot(), entity, engine, build)
    }

    /// Evaluate an entity through an external `ba-eval-gpu` stack hook at the
    /// current frame.
    pub fn evaluate_mesh_with_gpu(
        &self,
        entity: Id,
        hook: &dyn GpuStackEvaluator,
    ) -> Result<Snapshot> {
        evaluate_mesh_with_hook(&self.snapshot(), entity, hook, self.frame())
    }
}

/// Construct a stack adapter in a host which already depends on `ba-eval-gpu`.
/// `stack(frame)` supplies pose-dependent modifiers for the requested frame.
/// The host owns device selection and the memory budget; the DOM publishes
/// the evaluated result atomically with the rest of the frame.
#[macro_export]
macro_rules! native_eval_gpu {
    ($stack:expr, $budget:expr) => {{
        let stack = $stack;
        let budget = $budget;
        move |input: &$crate::dom::eval::GpuMesh,
              frame: i32|
              -> $crate::dom::Result<$crate::dom::eval::GpuMeshOutput> {
            let mesh = ::ba_eval_gpu::Mesh {
                positions: input.positions.clone(),
                faces: input.faces.clone(),
                edges: input.edges.clone(),
            };
            let modifiers = stack(frame);
            let result = ::ba_eval_gpu::evaluate(&mesh, &modifiers, 1, budget)?;
            Ok($crate::dom::eval::GpuMeshOutput {
                positions: result.positions,
                faces: result.faces,
                normals: result.normals,
                adapter: result.adapter,
            })
        }
    }};
}

/// RNA channel to the scalar SDNA slot the bridge reads for this ID, with
/// the property's hard range. A curve or driver may overshoot it; the
/// evaluated value is clamped as RNA does on assignment.
fn channel_field(
    id: ba_data_abi::blend::Value<'_>,
    path: &str,
    index: i32,
) -> Option<(&'static str, usize, [f32; 2])> {
    const ANY: [f32; 2] = [f32::MIN, f32::MAX];
    const POSITIVE: [f32; 2] = [0., f32::MAX];
    const PI: f32 = std::f32::consts::PI;
    let at = usize::try_from(index.max(0)).ok()?;
    let scalar = |field, range| (at == 0).then_some((field, 0, range));
    match (id.ty(), path) {
        ("Object", "location") => Some(("loc", at, ANY)),
        ("Object", "rotation_euler") => Some(("rot", at, ANY)),
        ("Object", "rotation_quaternion") => Some(("quat", at, ANY)),
        ("Object", "scale") => Some(("size", at, ANY)),
        ("Object", "delta_location") => Some(("dloc", at, ANY)),
        ("Object", "delta_rotation_euler") => Some(("drot", at, ANY)),
        ("Object", "delta_rotation_quaternion") => Some(("dquat", at, ANY)),
        ("Object", "rotation_axis_angle") => {
            if at == 0 {
                Some(("rotAngle", 0, ANY))
            } else if at <= 3 {
                Some(("rotAxis", at - 1, ANY))
            } else {
                None
            }
        }
        ("Object", "delta_scale") => Some(("dscale", at, ANY)),
        ("Camera", "lens") => scalar("lens", [1., f32::MAX]),
        ("Camera", "ortho_scale") => scalar("ortho_scale", [1e-6, f32::MAX]),
        ("Camera", "clip_start") => scalar("clipsta", [1e-6, f32::MAX]),
        ("Camera", "clip_end") => scalar("clipend", [1e-6, f32::MAX]),
        ("Camera", "shift_x") => scalar("shiftx", ANY),
        ("Camera", "shift_y") => scalar("shifty", ANY),
        ("Camera", "sensor_width") => scalar("sensor_x", [1., f32::MAX]),
        ("Camera", "sensor_height") => scalar("sensor_y", [1., f32::MAX]),
        ("Camera", "dof.focus_distance") => scalar("dof.focus_distance", POSITIVE),
        ("Camera", "dof.aperture_fstop") => scalar("dof.aperture_fstop", [1e-4, f32::MAX]),
        ("Camera", "dof.aperture_blades") => scalar("dof.aperture_blades", [0., 16.]),
        ("Camera", "dof.aperture_rotation") => scalar("dof.aperture_rotation", [-PI, PI]),
        ("Camera", "dof.aperture_ratio") => scalar("dof.aperture_ratio", [0.01, f32::MAX]),
        ("Lamp", "energy") => scalar(
            if id.field("energy_new").is_some() {
                "energy_new"
            } else {
                "energy"
            },
            ANY,
        ),
        ("Lamp", "color") => ["r", "g", "b"].get(at).map(|field| (*field, 0, POSITIVE)),
        ("Lamp", "shadow_soft_size") => scalar("radius", POSITIVE),
        ("Lamp", "spot_size") => scalar("spotsize", [1f32.to_radians(), PI]),
        ("Lamp", "spot_blend") => scalar("spotblend", [0., 1.]),
        ("Lamp", "size") => scalar("area_size", [1e-5, f32::MAX]),
        ("Lamp", "size_y") => scalar("area_sizey", [1e-5, f32::MAX]),
        ("Lamp", "angle") => scalar("sun_angle", [0., PI]),
        ("Material", "diffuse_color") => ["r", "g", "b", "a"]
            .get(at)
            .map(|field| (*field, 0, POSITIVE)),
        ("Material", "metallic") => scalar("metallic", [0., 1.]),
        ("Material", "roughness") => scalar("roughness", [0., 1.]),
        ("Material", "specular_intensity") => scalar("spec", [0., 1.]),
        ("World", "color") => ["horr", "horg", "horb"]
            .get(at)
            .map(|field| (*field, 0, POSITIVE)),
        _ => None,
    }
}

fn float_bytes(value: f32, endian: ba_data_abi::blend::Endian) -> [u8; 4] {
    match endian {
        ba_data_abi::blend::Endian::Little => value.to_le_bytes(),
        ba_data_abi::blend::Endian::Big => value.to_be_bytes(),
    }
}

fn int_bytes(value: i32, width: usize, endian: ba_data_abi::blend::Endian) -> Option<Vec<u8>> {
    Some(match (width, endian) {
        (1, _) => vec![value as u8],
        (2, ba_data_abi::blend::Endian::Little) => (value as i16).to_le_bytes().to_vec(),
        (2, ba_data_abi::blend::Endian::Big) => (value as i16).to_be_bytes().to_vec(),
        (4, ba_data_abi::blend::Endian::Little) => value.to_le_bytes().to_vec(),
        (4, ba_data_abi::blend::Endian::Big) => value.to_be_bytes().to_vec(),
        _ => return None,
    })
}

fn double_bytes(value: f32, endian: ba_data_abi::blend::Endian) -> [u8; 8] {
    let bits = f64::from(value).to_bits();
    match endian {
        ba_data_abi::blend::Endian::Little => bits.to_le_bytes(),
        ba_data_abi::blend::Endian::Big => bits.to_be_bytes(),
    }
}

const IDP_INT: i64 = 1;
const IDP_FLOAT: i64 = 2;
const IDP_ARRAY: i64 = 5;
const IDP_GROUP: i64 = 6;
const IDP_DOUBLE: i64 = 8;
const IDP_IDPARRAY: i64 = 9;
const IDP_BOOLEAN: i64 = 10;

enum IdpropSegment {
    Key(String),
    Index(usize),
    Member(String),
}

enum IdpropTarget<'a> {
    Scalar(ba_data_abi::blend::Value<'a>),
    Element {
        prop: ba_data_abi::blend::Value<'a>,
        index: usize,
    },
}

fn parse_idprop_path(path: &str) -> Option<Vec<IdpropSegment>> {
    if !path.starts_with('[') {
        return None;
    }
    let bytes = path.as_bytes();
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < bytes.len() {
        if bytes[pos] == b'[' {
            pos += 1;
            let quote = *bytes.get(pos)?;
            if quote == b'"' || quote == b'\'' {
                pos += 1;
                let start = pos;
                let mut escaped = false;
                let mut end = None;
                while pos < bytes.len() {
                    let byte = bytes[pos];
                    if escaped {
                        escaped = false;
                        pos += 1;
                    } else if byte == b'\\' {
                        escaped = true;
                        pos += 1;
                    } else if byte == quote {
                        end = Some(pos);
                        pos += 1;
                        break;
                    } else {
                        pos += 1;
                    }
                }
                let end = end?;
                if bytes.get(pos) != Some(&b']') {
                    return None;
                }
                pos += 1;
                let raw = &bytes[start..end];
                let mut key = Vec::with_capacity(raw.len());
                let mut at = 0usize;
                while at < raw.len() {
                    let byte = raw[at];
                    if byte == b'\\' && at + 1 < raw.len() {
                        let mapped = match raw[at + 1] {
                            b'"' => Some(b'"'),
                            b'\\' => Some(b'\\'),
                            b't' => Some(b'\t'),
                            b'n' => Some(b'\n'),
                            b'r' => Some(b'\r'),
                            b'a' => Some(0x07),
                            b'b' => Some(0x08),
                            b'f' => Some(0x0c),
                            _ => None,
                        };
                        if let Some(value) = mapped {
                            key.push(value);
                            at += 2;
                            continue;
                        }
                    }
                    key.push(byte);
                    at += 1;
                }
                out.push(IdpropSegment::Key(
                    String::from_utf8(key).unwrap_or_else(|error| {
                        String::from_utf8_lossy(error.as_bytes()).into_owned()
                    }),
                ));
            } else {
                let start = pos;
                while pos < bytes.len() && bytes[pos] != b']' {
                    pos += 1;
                }
                if pos == start || pos >= bytes.len() {
                    return None;
                }
                let text = std::str::from_utf8(&bytes[start..pos]).ok()?;
                let index = text.trim().parse::<i64>().ok()?;
                out.push(IdpropSegment::Index(usize::try_from(index).ok()?));
                pos += 1;
            }
            if bytes.get(pos) == Some(&b'.') {
                pos += 1;
            }
        } else {
            let start = pos;
            while pos < bytes.len() && bytes[pos] != b'.' && bytes[pos] != b'[' {
                pos += 1;
            }
            if pos == start {
                return None;
            }
            let name = std::str::from_utf8(&bytes[start..pos]).ok()?;
            out.push(IdpropSegment::Member(name.to_owned()));
            if bytes.get(pos) == Some(&b'.') {
                pos += 1;
            }
        }
    }
    if !matches!(out.first(), Some(IdpropSegment::Key(_))) {
        return None;
    }
    Some(out)
}

fn idprop_child<'a>(group: ba_data_abi::blend::Value<'a>, name: &str) -> Option<ba_data_abi::blend::Value<'a>> {
    if group.ty() != "IDProperty" || group.int("type") != IDP_GROUP {
        return None;
    }
    if group
        .field("data.group")
        .and_then(|list| list.follow("first"))
        .is_some()
    {
        return group
            .list("data.group")
            .find(|child| child.ty() == "IDProperty" && child.string("name") == name);
    }
    let declared = group.int("len");
    if declared <= 0 {
        return None;
    }
    let declared = usize::try_from(declared).ok()?;
    let width = group.header().pointer_size;
    if width == 0 {
        return None;
    }
    let available = group.data("data.pointer")?.len() / width;
    (0..declared.min(available)).find_map(|index| {
        let old = idprop_pointer_at(group, index)?;
        if old == 0 {
            return None;
        }
        group
            .get(old)
            .filter(|child| child.ty() == "IDProperty" && child.string("name") == name)
    })
}

fn idprop_pointer_at(prop: ba_data_abi::blend::Value<'_>, index: usize) -> Option<u64> {
    let len = usize::try_from(prop.int("len")).ok()?;
    if index >= len {
        return None;
    }
    let width = prop.header().pointer_size;
    let bytes = prop.data("data.pointer")?;
    let start = index.checked_mul(width)?;
    let chunk = bytes.get(start..start.checked_add(width)?)?;
    match width {
        4 => Some(u64::from(prop.header().endian.u32(chunk.try_into().ok()?))),
        8 => Some(prop.header().endian.u64(chunk.try_into().ok()?)),
        _ => None,
    }
}

fn idprop_member_index(name: &str, len: usize) -> Option<usize> {
    let bytes = name.as_bytes();
    if bytes.len() != 1 {
        return None;
    }
    let index = match bytes[0] {
        b'x' | b'r' => 0,
        b'y' | b'g' => 1,
        b'z' | b'b' => 2,
        b'w' | b'a' => 3,
        _ => return None,
    };
    (index < len).then_some(index)
}

fn resolve_idprop<'a>(
    id: ba_data_abi::blend::Value<'a>,
    path: &str,
    channel_index: i32,
) -> Option<IdpropTarget<'a>> {
    let segments = parse_idprop_path(path)?;
    let IdpropSegment::Key(first) = segments.first()? else {
        return None;
    };
    let root = id
        .follow("id.properties")
        .or_else(|| id.follow("properties"))?;
    let mut prop = idprop_child(root, first)?;
    let mut element = None;
    let last = segments.len() - 1;
    for (position, segment) in segments.iter().enumerate().skip(1) {
        let terminal = position == last;
        match segment {
            IdpropSegment::Key(name) => {
                if element.is_some() {
                    return None;
                }
                prop = idprop_child(prop, name)?;
            }
            IdpropSegment::Index(index) => {
                if element.is_some() {
                    return None;
                }
                match prop.int("type") {
                    IDP_ARRAY if prop.int("subtype") == IDP_GROUP => {
                        let old = idprop_pointer_at(prop, *index)?;
                        prop = prop
                            .get(old)
                            .filter(|child| child.ty() == "IDProperty")?;
                    }
                    IDP_ARRAY => {
                        if !terminal {
                            return None;
                        }
                        element = Some(*index);
                    }
                    IDP_IDPARRAY => {
                        prop = prop.array("data.pointer").nth(*index)?;
                        if prop.ty() != "IDProperty" {
                            return None;
                        }
                    }
                    _ => return None,
                }
            }
            IdpropSegment::Member(name) => {
                if element.is_some() {
                    return None;
                }
                if prop.int("type") == IDP_GROUP {
                    prop = idprop_child(prop, name)?;
                } else if matches!(prop.int("type"), IDP_ARRAY | IDP_IDPARRAY) {
                    let len = usize::try_from(prop.int("len")).ok()?;
                    let index = idprop_member_index(name, len)?;
                    if prop.int("type") == IDP_IDPARRAY {
                        prop = prop.array("data.pointer").nth(index)?;
                        if prop.ty() != "IDProperty" {
                            return None;
                        }
                    } else if prop.int("subtype") == IDP_GROUP {
                        let old = idprop_pointer_at(prop, index)?;
                        prop = prop
                            .get(old)
                            .filter(|child| child.ty() == "IDProperty")?;
                    } else if terminal {
                        element = Some(index);
                    } else {
                        return None;
                    }
                } else {
                    return None;
                }
            }
        }
    }
    let at = usize::try_from(channel_index.max(0)).ok()?;
    if prop.int("type") == IDP_ARRAY {
        if prop.int("subtype") == IDP_GROUP {
            return None;
        }
        let len = usize::try_from(prop.int("len")).ok()?;
        let index = element.unwrap_or(at);
        if index >= len {
            return None;
        }
        Some(IdpropTarget::Element { prop, index })
    } else if element.is_some() || at != 0 || prop.int("type") == IDP_IDPARRAY {
        None
    } else {
        Some(IdpropTarget::Scalar(prop))
    }
}

fn idprop_patch(
    id: ba_data_abi::blend::Value<'_>,
    path: &str,
    index: i32,
    value: f32,
    endian: ba_data_abi::blend::Endian,
) -> Option<(super::Key, usize, Vec<u8>)> {
    if !value.is_finite() {
        return None;
    }
    match resolve_idprop(id, path, index)? {
        IdpropTarget::Scalar(prop) => {
            let slot = prop.field("data.val")?;
            let offset = slot.offset();
            let bytes = match prop.int("type") {
                IDP_INT if slot.bytes().len() == 4 => {
                    int_bytes(value.round() as i32, 4, endian)?
                }
                IDP_BOOLEAN if slot.bytes().len() == 4 => {
                    int_bytes(i32::from(value != 0.0), 4, endian)?
                }
                IDP_FLOAT if slot.bytes().len() == 4 => float_bytes(value, endian).to_vec(),
                IDP_DOUBLE => double_bytes(value, endian).to_vec(),
                _ => return None,
            };
            let block = id.block(prop.old())?;
            let payload = id.file().payload(block);
            let end = offset.checked_add(bytes.len())?;
            if end > payload.len() || &payload[offset..end] == bytes.as_slice() {
                return None;
            }
            Some((super::Key::data(id.old(), prop.old()), offset, bytes))
        }
        IdpropTarget::Element { prop, index } => {
            let len = usize::try_from(prop.int("len")).ok()?;
            if index >= len {
                return None;
            }
            let (width, bytes) = match prop.int("subtype") {
                IDP_INT => (4, int_bytes(value.round() as i32, 4, endian)?),
                IDP_BOOLEAN => (1, vec![u8::from(value != 0.0)]),
                IDP_FLOAT => (4, float_bytes(value, endian).to_vec()),
                IDP_DOUBLE => (8, double_bytes(value, endian).to_vec()),
                _ => return None,
            };
            let old = prop.ptr("data.pointer");
            if old == 0 {
                return None;
            }
            let offset = index.checked_mul(width)?;
            let end = offset.checked_add(width)?;
            let data = prop.data("data.pointer")?;
            if end > data.len() {
                return None;
            }
            let _ = id.block(old)?;
            if &data[offset..end] == bytes.as_slice() {
                return None;
            }
            Some((super::Key::data(id.old(), old), offset, bytes))
        }
    }
}

/// Resolve an animated `bNodeTree` socket `default_value` channel to the owned
/// SDNA `bNodeSocketValue*` block, byte offset and replacement bytes.
fn node_socket_patch(
    owner_id_old: u64,
    tree: ba_data_abi::blend::Value<'_>,
    path: &str,
    index: i32,
    value: f32,
    endian: ba_data_abi::blend::Endian,
) -> Option<(super::Key, usize, Vec<u8>)> {
    if !value.is_finite() || tree.ty() != "bNodeTree" {
        return None;
    }
    let (node_name, is_output, selector) =
        ba_anim::binding::parse_node_socket_default_path(path).ok()??;
    let node = tree.list("nodes").find(|node| {
        let name = node.string("name");
        name == node_name
            || (name.is_empty() && node.string("label") == node_name)
            || node.string("label") == node_name
    })?;
    let list_name = if is_output { "outputs" } else { "inputs" };
    let socket = match selector {
        ba_anim::binding::SocketSelector::Index(i) => node.list(list_name).nth(i)?,
        ba_anim::binding::SocketSelector::Name(ref wanted) => node
            .list(list_name)
            .find(|s| s.string("identifier") == wanted)
            .or_else(|| node.list(list_name).find(|s| s.string("name") == wanted))?,
    };
    let default_val = socket.follow("default_value")?;
    let (slot, bytes) = match default_val.ty() {
        "bNodeSocketValueFloat" if matches!(index, 0 | -1) => {
            let slot = default_val.field("value")?.at(0)?;
            if slot.bytes().len() != 4 {
                return None;
            }
            (slot, float_bytes(value, endian).to_vec())
        }
        "bNodeSocketValueRGBA" if (0..4).contains(&index) => {
            let slot = default_val.field("value")?.at(index as usize)?;
            if slot.bytes().len() != 4 {
                return None;
            }
            (slot, float_bytes(value, endian).to_vec())
        }
        "bNodeSocketValueVector" if (0..3).contains(&index) => {
            let slot = default_val.field("value")?.at(index as usize)?;
            if slot.bytes().len() != 4 {
                return None;
            }
            (slot, float_bytes(value, endian).to_vec())
        }
        "bNodeSocketValueInt" if matches!(index, 0 | -1) => {
            let slot = default_val.field("value")?.at(0)?;
            let bytes = int_bytes(value.round() as i32, slot.bytes().len(), endian)?;
            (slot, bytes)
        }
        "bNodeSocketValueBoolean" if matches!(index, 0 | -1) => {
            let slot = default_val.field("value")?.at(0)?;
            let b = i32::from(value != 0.0);
            let bytes = int_bytes(b, slot.bytes().len(), endian)?;
            (slot, bytes)
        }
        _ => return None,
    };
    if slot.bytes() == bytes.as_slice() {
        return None;
    }
    Some((
        super::Key::data(owner_id_old, default_val.old()),
        slot.offset(),
        bytes,
    ))
}

/// The bit of an object's visibility flags that RNA property `path` is.
fn visibility_bit(path: &str) -> Option<u8> {
    match path {
        "hide_viewport" => Some(1),
        "hide_render" => Some(1 << 2),
        _ => None,
    }
}

/// Whether an object's animation can show or hide it: an action that keys a visibility
/// flag, or NLA strips, which name actions of their own.
fn keys_visibility(
    file: &ba_data_abi::blend::Blend<'_>,
    data: &ba_data_abi::blend::rig::AnimData,
    preloaded: Option<&[ba_data_abi::blend::rig::Action]>,
) -> bool {
    if !data.tracks.is_empty() {
        return true;
    }
    if data.action == 0 {
        return false;
    }
    if let Some(actions) = preloaded {
        let found = if actions.len() >= 16 {
            actions
                .binary_search_by_key(&data.action, |a| a.old)
                .ok()
                .map(|i| &actions[i])
                .or_else(|| actions.iter().find(|a| a.old == data.action))
        } else {
            actions.iter().find(|a| a.old == data.action)
        };
        return found.is_some_and(|action| {
            action
                .all_fcurves()
                .any(|curve| visibility_bit(curve.path()).is_some())
        });
    }
    file.get(data.action)
        .and_then(ba_data_abi::blend::rig::action)
        .is_some_and(|action| {
            action
                .all_fcurves()
                .any(|curve| visibility_bit(curve.path()).is_some())
        })
}

/// The object's address, the byte of its visibility flags that holds `bit` and whether to
/// set it, when sampled `value` differs from what is stored. Animation writes a boolean as
/// the integer part of the value.
fn visibility_patch(
    id: ba_data_abi::blend::Value<'_>,
    bit: u8,
    value: f32,
    endian: ba_data_abi::blend::Endian,
) -> Option<(u64, usize, u8, bool)> {
    let dna = id.file().dna();
    let record = dna.find(id.ty())?;
    let (flags, pointer) = ["visibility_flag", "restrictflag"]
        .into_iter()
        .find_map(|name| Some((id.field(name)?, dna.field(record, name)?.pointer)))?;
    let low = low_byte(
        flags.offset(),
        flags.bytes().len(),
        pointer,
        id.bytes().len(),
        endian,
    )?;
    let hidden = value.is_finite() && value as i32 != 0;
    if (id.bytes()[low] & bit != 0) == hidden {
        return None;
    }
    Some((id.old(), low, bit, hidden))
}

/// The byte that holds the lowest bits of an integer field of `len` bytes at `offset` in a
/// record of `record` bytes. None for a pointer, for a field of no bytes, as a file's schema
/// can declare one, and for a field that does not lie within the record.
/// The address, byte and bit of a boolean field packed into an integer flag,
/// when sampled `value` differs from what is stored.
fn field_bit_patch(
    id: ba_data_abi::blend::Value<'_>,
    path: &str,
    bit: u8,
    value: f32,
    endian: ba_data_abi::blend::Endian,
) -> Option<(u64, usize, u8, bool)> {
    let field = id.field(path)?;
    let low = low_byte(
        field.offset(),
        field.bytes().len(),
        false,
        id.bytes().len(),
        endian,
    )?;
    let on = value.is_finite() && value as i32 != 0;
    if (id.bytes()[low] & bit != 0) == on {
        return None;
    }
    Some((id.old(), low, bit, on))
}

fn low_byte(
    offset: usize,
    len: usize,
    pointer: bool,
    record: usize,
    endian: ba_data_abi::blend::Endian,
) -> Option<usize> {
    let last = len.checked_sub(1)?;
    if pointer || offset.checked_add(last)? >= record {
        return None;
    }
    Some(match endian {
        ba_data_abi::blend::Endian::Little => offset,
        ba_data_abi::blend::Endian::Big => offset + last,
    })
}

/// Hooks are host-side evaluators, never executable data from the blend.
pub type StackHook = Arc<dyn GpuStackEvaluator + Send + Sync>;

/// Sample animated channels and drivers on the authored stream and return
/// an owned patched `Blend<'static>` sharing the base buffer and parsed indexes/DNA
/// in O(1) via per-block overrides when any channel differs from the authored value.
/// When `adt_owners` / `preloaded_actions` are provided from a verified `DependencyPlan`,
/// only IDs that actually carry `adt` are visited and actions are not re-decoded.
pub(crate) fn compute_channel_patches_blend(
    file: &ba_data_abi::blend::Blend<'static>,
    adt_owners: Option<&[([u8; 2], u64)]>,
    preloaded_actions: Option<(&[ba_data_abi::blend::rig::Action], &ba_anim::fmodifier::Stacks)>,
) -> Result<Option<ba_data_abi::blend::Blend<'static>>> {
    let Some((flags, patches)) = collect_channel_patches(file, adt_owners, preloaded_actions)
    else {
        return Ok(None);
    };
    let mut block_patches: std::collections::HashMap<usize, Vec<u8>> =
        std::collections::HashMap::new();
    for (old, offset, bit, hidden) in flags {
        let block = file
            .block(old)
            .ok_or_else(|| ShimError::missing("missing visibility block"))?;
        if offset >= block.len {
            return Err(ShimError::range("visibility flags outside the object"));
        }
        let buf = block_patches
            .entry(block.start)
            .or_insert_with(|| file.payload(block).to_vec());
        let byte = buf
            .get_mut(offset)
            .ok_or_else(|| ShimError::range("visibility flags outside blend"))?;
        *byte = if hidden { *byte | bit } else { *byte & !bit };
    }
    for (key, offset, patch_bytes) in patches {
        let block = if key.is_data() {
            file.get(key.owner)
                .and_then(|owner| owner.block(key.old()))
                .ok_or_else(|| ShimError::missing("missing channel patch data block"))?
        } else {
            file.block(key.old())
                .ok_or_else(|| ShimError::missing("missing channel patch block"))?
        };
        let end = offset
            .checked_add(patch_bytes.len())
            .filter(|&e| e <= block.len)
            .ok_or_else(|| ShimError::range("channel patch outside block"))?;
        let buf = block_patches
            .entry(block.start)
            .or_insert_with(|| file.payload(block).to_vec());
        buf[offset..end].copy_from_slice(&patch_bytes);
    }
    Ok(Some(file.with_block_overrides(block_patches)?))
}

/// Sample animated channels and drivers on the authored stream and return
/// the patched bytes when any channel differs from the authored value.
pub(crate) fn compute_channel_patches(file: &ba_data_abi::blend::Blend<'static>) -> Result<Option<Vec<u8>>> {
    Ok(compute_channel_patches_blend(file, None, None)?.map(|b| b.as_bytes().to_vec()))
}

type ChannelPatchSet = (
    Vec<(u64, usize, u8, bool)>,
    Vec<(super::Key, usize, Vec<u8>)>,
);

fn collect_channel_patches(
    file: &ba_data_abi::blend::Blend<'static>,
    adt_owners: Option<&[([u8; 2], u64)]>,
    preloaded_actions: Option<(&[ba_data_abi::blend::rig::Action], &ba_anim::fmodifier::Stacks)>,
) -> Option<ChannelPatchSet> {
    if let Some(owners) = adt_owners
        && owners.is_empty()
    {
        return None;
    }
    let endian = file.header().endian;
    let frame = super::scene(file).map_or(1f32, |s| s.int("r.cfra") as f32 + s.float("r.subframe"));
    let mut actions_cache: Option<(Vec<ba_data_abi::blend::rig::Action>, ba_anim::fmodifier::Stacks)> = None;
    let mut patches: Vec<(super::Key, usize, Vec<u8>)> = Vec::new();
    let mut flags = Vec::new();

    let eval_adt =
        |owner: ba_data_abi::blend::Value<'_>,
         sample_action: bool,
         only_visibility: bool,
         cache: &mut Option<(Vec<ba_data_abi::blend::rig::Action>, ba_anim::fmodifier::Stacks)>|
         -> Option<(ba_anim::action::Values, ba_anim::action::Values)> {
            let adt = owner.follow("adt")?;
            let mut action_vals = ba_anim::action::Values::new();
            if sample_action
                && let Some(data) = ba_anim::action::anim_data(owner)
                && (data.action != 0 || !data.tracks.is_empty())
            {
                let (actions, stacks): (&[ba_data_abi::blend::rig::Action], &ba_anim::fmodifier::Stacks) =
                    if let Some((acts, st)) = preloaded_actions {
                        (acts, st)
                    } else {
                        let (acts, st) = cache.get_or_insert_with(|| {
                            let acts: Vec<_> = file.actions().collect();
                            let st = ba_anim::fmodifier::stacks(file, &acts);
                            (acts, st)
                        });
                        (acts.as_slice(), st)
                    };
                if let Ok(mut sampled) = ba_anim::action::evaluate_with(
                    &data,
                    actions,
                    frame,
                    &ba_anim::action::Values::new(),
                    stacks,
                ) {
                    if only_visibility {
                        sampled.retain(|(path, _), _| visibility_bit(path).is_some());
                    }
                    action_vals = sampled;
                }
            }
            let mut driver_vals = ba_anim::action::Values::new();
            // An existing file can contain non-simple drivers, and a
            // simple one can divide by zero. Those channels keep their
            // authored value; there is no interpreter fallback.
            if adt.ptr("drivers.first") != 0
                && let Ok(drivers) = ba_anim::driver::Drivers::read_at(owner, frame)
            {
                let mut driven = action_vals.clone();
                if drivers.evaluate(frame, &mut driven).is_ok() {
                    for (dpath, dindex) in drivers.driven_channels() {
                        if let Some(&val) = driven.get(&(dpath.to_owned(), dindex)) {
                            driver_vals.insert((dpath.to_owned(), dindex), val);
                        }
                    }
                }
            }
            Some((action_vals, driver_vals))
        };

    let mut process_id = |code: &str, id: ba_data_abi::blend::Value<'_>| {
        if code == "NT" {
            if let Some((action_vals, driver_vals)) = eval_adt(id, true, false, &mut actions_cache)
            {
                for values in [action_vals, driver_vals] {
                    for ((path, index), value) in values {
                        if let Some(patch) =
                            node_socket_patch(id.old(), id, &path, index, value, endian)
                                .or_else(|| idprop_patch(id, &path, index, value, endian))
                        {
                            patches.push(patch);
                        }
                    }
                }
            }
            return;
        }
        let sample_action = code != "OB"
            || ba_anim::action::anim_data(id).is_some_and(|data| {
                keys_visibility(file, &data, preloaded_actions.map(|(a, _)| a))
            });
        if let Some((action_vals, driver_vals)) =
            eval_adt(id, sample_action, code == "OB", &mut actions_cache)
        {
            let embedded_tree = matches!(code, "MA" | "WO" | "LA")
                .then(|| id.follow("nodetree").filter(|t| t.ty() == "bNodeTree"))
                .flatten();
            for values in [action_vals, driver_vals] {
                for ((path, index), value) in values {
                    if code == "OB"
                        && let Some(bit) = visibility_bit(&path)
                    {
                        flags.extend(visibility_patch(id, bit, value, endian));
                        continue;
                    }
                    if code == "CA" && path == "dof.use_dof" {
                        flags.extend(field_bit_patch(id, "dof.flag", 1, value, endian));
                        continue;
                    }
                    if let Some(tree) = embedded_tree
                        && let Some(patch) =
                            node_socket_patch(id.old(), tree, &path, index, value, endian)
                    {
                        patches.push(patch);
                        continue;
                    }
                    let Some(field) = channel_field(id, &path, index) else {
                        if let Some(patch) = idprop_patch(id, &path, index, value, endian) {
                            patches.push(patch);
                        }
                        continue;
                    };
                    let Some(slot) = id.field(field.0).and_then(|v| v.at(field.1)) else {
                        continue;
                    };
                    let [min, max] = field.2;
                    if slot.bytes().len() == 4 && slot.ty() == "float" && value.is_finite() {
                        let bytes = float_bytes(value.clamp(min, max), endian);
                        if slot.bytes() != bytes.as_slice() {
                            patches.push((super::Key::id(id.old()), slot.offset(), bytes.to_vec()));
                        }
                    } else if value.is_finite()
                        && matches!(
                            slot.ty(),
                            "int" | "short" | "ushort" | "char" | "uchar" | "bool"
                        )
                        && let Some(bytes) = int_bytes(
                            value.clamp(min, max).round() as i32,
                            slot.bytes().len(),
                            endian,
                        )
                        && slot.bytes() != bytes.as_slice()
                    {
                        patches.push((super::Key::id(id.old()), slot.offset(), bytes));
                    }
                }
            }
        }
        if matches!(code, "MA" | "WO" | "LA")
            && let Some(tree) = id.follow("nodetree").filter(|t| t.ty() == "bNodeTree")
            && let Some((action_vals, driver_vals)) =
                eval_adt(tree, true, false, &mut actions_cache)
        {
            for values in [action_vals, driver_vals] {
                for ((path, index), value) in values {
                    if let Some(patch) =
                        node_socket_patch(id.old(), tree, &path, index, value, endian)
                            .or_else(|| idprop_patch(tree, &path, index, value, endian))
                    {
                        patches.push(patch);
                    }
                }
            }
        }
    };
    if let Some(owners) = adt_owners {
        for &(pair, old) in owners {
            let Some(val) = file.get(old) else {
                continue;
            };
            if let Ok(code) = std::str::from_utf8(&pair) {
                process_id(code, val);
            }
        }
    } else {
        for code in ["OB", "CA", "LA", "MA", "WO", "NT"] {
            for id in file.ids(code) {
                process_id(code, id);
            }
        }
    }
    if patches.is_empty() && flags.is_empty() {
        return None;
    }
    Some((flags, patches))
}

impl super::Document {
    /// Lower the authored bytes again and reapply sampled channels and stacks.
    pub(super) fn reevaluated(&self) -> Result<Self> {
        let mut doc = self.clone();
        self.eval_cache.clear();
        let authored = self.file.blend().clone_shared();
        let namespace = self.file.namespace();
        let document_id = self.file.document_id();
        match compute_channel_patches_blend(&authored, None, None)? {
            Some(patched) => {
                let (sampled, graph) = lower_blend_rev(
                    patched,
                    &self.path,
                    Some(namespace),
                    Some(document_id),
                    Some(&self.eval_cache),
                    None,
                )?;
                let original = Arc::clone(sampled.original());
                doc.file = Arc::new(BlendSidecar::unlowered(
                    authored,
                    namespace,
                    document_id,
                    original,
                ));
                doc.evaluated = Some(sampled);
                doc.graph = graph;
            }
            None => {
                let dir = self
                    .path
                    .parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .unwrap_or(Path::new("."));
                let loaded = blend_bridge::load_blend_cached(
                    authored,
                    dir,
                    Some(namespace),
                    Some(document_id),
                    Some(&self.eval_cache),
                )?;
                let sidecar = Arc::new(loaded.sidecar);
                let graph = Arc::clone(sidecar.original());
                doc.file = sidecar;
                doc.evaluated = None;
                doc.graph = graph;
            }
        }
        doc.apply_stacks_only()?;
        Ok(doc)
    }

    pub(super) fn evaluated(&self) -> &BlendSidecar {
        self.evaluated.as_deref().unwrap_or(&self.file)
    }

    pub(super) fn apply_stacks_only(&mut self) -> Result<()> {
        self.stacks
            .retain(|key, _| self.lifetimes.contains_key(key));
        for (&key, hook) in &self.stacks {
            let name = key.value(self.file.blend())?.id_name();
            // An object outside the scene, or one whose data was detached,
            // has nothing to evaluate until it returns.
            let Some(id) = self.evaluated().object_id(name).filter(|id| {
                self.graph
                    .entity(*id)
                    .is_some_and(|entity| self.graph.mesh(entity.geometry).is_some())
            }) else {
                continue;
            };
            self.graph = Arc::new(evaluate_mesh_with_hook(
                &self.graph,
                id,
                hook.as_ref(),
                self.frame(),
            )?);
        }
        Ok(())
    }
}

impl NativeEngine {
    /// Attach or detach a resident mesh evaluator. A failing candidate leaves
    /// both the old evaluator and the published snapshot in place.
    pub fn set_gpu_stack(&mut self, object: super::Handle, hook: Option<StackHook>) -> Result<()> {
        if self.kind(object)? != super::Kind::Object {
            return Err(ShimError::value("expected a mesh object"));
        }
        let mut doc = self.doc.clone();
        doc.authored_rev = super::next_authored_rev();
        doc.plan_rev = super::next_authored_rev();
        match hook {
            Some(hook) => {
                doc.stacks.insert(object.key, hook);
            }
            None => {
                doc.stacks.remove(&object.key);
            }
        }
        let doc = doc.reevaluated()?;
        if self.in_transaction {
            self.doc = doc;
            Ok(())
        } else {
            let graph = (*doc.graph).clone();
            self.publish(doc, graph)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dom::ResetSpec;
    #[test]
    fn sampled_driver_updates_graph_without_baking_channels() -> Result<()> {
        let mut engine = NativeEngine::from_bytes(
            &ResetSpec {
                factory: true,
                ..Default::default()
            }
            .encode()?,
        )?;
        let cube = engine.find(crate::dom::Kind::Object, "Cube")?;
        let curve = engine.driver_add(cube, "location", 0)?[0];
        engine.driver_set_expression(curve, "frame * 2")?;
        engine.frame_set(7)?;
        assert_eq!(engine.evaluated_mesh_named("Cube")?.transform[3], 14.);
        assert_eq!(engine.value(cube)?.float("loc"), 0.);
        let reopened = NativeEngine::from_bytes(engine.exact_save())?;
        assert_eq!(reopened.frame(), 7);
        assert_eq!(reopened.evaluated_mesh_named("Cube")?.transform[3], 14.);
        Ok(())
    }
    #[test]
    fn keyed_visibility_shows_and_hides_as_the_scene_seeks() -> Result<()> {
        let mut engine = NativeEngine::from_bytes(
            &ResetSpec {
                factory: true,
                ..Default::default()
            }
            .encode()?,
        )?;
        let cube = engine.find(crate::dom::Kind::Object, "Cube")?;
        // Hidden up to frame 2, shown on frames 3 and 4, hidden again from frame 5.
        for (hidden, frame) in [(true, 2.), (false, 3.), (true, 5.)] {
            for property in ["hide_render", "hide_viewport"] {
                engine.set_json(cube, property, serde_json::json!(hidden))?;
                engine.keyframe_insert(cube, property, -1, Some(frame))?;
            }
        }
        let stored = engine.exact_save().len();
        for (frame, shown) in [(1, false), (2, false), (3, true), (5, false), (9, false)] {
            engine.frame_set(frame)?;
            let mesh = engine.evaluated_mesh_named("Cube")?;
            assert_eq!(mesh.visibility != 0, shown, "frame {frame}");
            // The flags the document stores are the author's, whatever the frame.
            assert_eq!(
                engine.get_json(cube, "hide_render")?,
                serde_json::json!(true)
            );
            assert_eq!(engine.exact_save().len(), stored);
        }
        // Renders and viewports are keyed apart: a render shows what only viewports hide.
        engine.keyframe_delete(cube, "hide_render", -1, Some(5.))?;
        engine.frame_set(6)?;
        assert_ne!(engine.evaluated_mesh_named("Cube")?.visibility, 0);
        // A driver decides alike.
        let mut engine = NativeEngine::from_bytes(
            &ResetSpec {
                factory: true,
                ..Default::default()
            }
            .encode()?,
        )?;
        let cube = engine.find(crate::dom::Kind::Object, "Cube")?;
        let curve = engine.driver_add(cube, "hide_render", 0)?[0];
        engine.driver_set_expression(curve, "frame > 3")?;
        for (frame, shown) in [(2, true), (4, false), (3, true)] {
            engine.frame_set(frame)?;
            let mesh = engine.evaluated_mesh_named("Cube")?;
            assert_eq!(mesh.visibility != 0, shown, "frame {frame}");
        }
        Ok(())
    }
    #[test]
    fn a_visibility_flag_is_patched_only_inside_its_record() -> Result<()> {
        use ba_data_abi::blend::Endian::{Big, Little};
        // The low byte of a two-byte field, first or last by byte order.
        assert_eq!(low_byte(10, 2, false, 64, Little), Some(10));
        assert_eq!(low_byte(10, 2, false, 64, Big), Some(11));
        assert_eq!(low_byte(63, 1, false, 64, Big), Some(63));
        for endian in [Little, Big] {
            // A field a schema declares with no bytes, also as the record's last member.
            assert_eq!(low_byte(10, 0, false, 64, endian), None);
            assert_eq!(low_byte(64, 0, false, 64, endian), None);
            // A pointer, a field that leaves the record, an offset that overflows.
            assert_eq!(low_byte(10, 8, true, 64, endian), None);
            assert_eq!(low_byte(63, 2, false, 64, endian), None);
            assert_eq!(low_byte(64, 1, false, 64, endian), None);
            assert_eq!(low_byte(usize::MAX, 2, false, 64, endian), None);
        }
        // The flags of a real object are an integer inside it, and are patched.
        let engine = NativeEngine::from_bytes(
            &ResetSpec {
                factory: true,
                ..Default::default()
            }
            .encode()?,
        )?;
        let cube = engine.find(crate::dom::Kind::Object, "Cube")?;
        let id = engine.value(cube)?;
        let endian = engine.document().header().endian;
        let flags = id
            .field("visibility_flag")
            .or_else(|| id.field("restrictflag"))
            .unwrap();
        assert_eq!(
            visibility_patch(id, 1 << 2, 1., endian),
            Some((cube.old(), flags.offset(), 1 << 2, true))
        );
        assert_eq!(visibility_patch(id, 1 << 2, 0., endian), None);
        Ok(())
    }
    #[test]
    fn evaluated_mesh_and_stack_keep_the_pinned_input() -> Result<()> {
        let bytes = ResetSpec {
            factory: true,
            ..Default::default()
        }
        .encode()?;
        let engine = NativeEngine::from_bytes(&bytes)?;
        let original = engine.evaluated_mesh_named("Cube")?;
        let gpu = |input: &GpuMesh, frame: i32| -> Result<GpuMeshOutput> {
            assert_eq!(frame, engine.frame());
            Ok(GpuMeshOutput {
                positions: input
                    .positions
                    .iter()
                    .map(|p| [p[0] + 2., p[1], p[2]])
                    .collect(),
                normals: vec![[0., 0., 1.]; input.positions.len()],
                faces: input.faces.clone(),
                adapter: "test".into(),
            })
        };
        let derived = engine.evaluate_mesh_with_gpu(original.entity, &gpu)?;
        let moved = evaluated_mesh(&derived, original.entity)?;
        assert_eq!(moved.positions[0][0], original.positions[0][0] + 2.);
        assert_eq!(moved.triangles, original.triangles);
        assert_eq!(
            engine.evaluated_mesh(original.entity)?.positions,
            original.positions
        );
        let geo = engine.evaluate_mesh_stack(original.entity, &Engine::cpu(), &[])?;
        assert_eq!(evaluated_mesh(&geo, original.entity)?.triangles.len(), 12);
        Ok(())
    }

    #[test]
    fn material_and_world_node_tree_keyframes_and_drivers_evaluate_bsg1() -> Result<()> {
        use crate::dom::Kind;
        use ba_data_abi::scene_graph::shader::Value as ShaderValue;

        let mut engine = NativeEngine::from_bytes(
            &ResetSpec {
                factory: true,
                ..Default::default()
            }
            .encode()?,
        )?;
        let cube = engine.find(Kind::Object, "Cube")?;
        let ctl = engine.create_object("Ctl", None)?;
        let scene = engine.active_scene()?;
        engine.set_vec(ctl, "location", &[0.4, 0.0, 0.0])?;
        engine.keyframe_insert(ctl, "location", 0, Some(1.0))?;
        engine.set_vec(ctl, "location", &[1.6, 0.0, 0.0])?;
        engine.keyframe_insert(ctl, "location", 0, Some(50.0))?;
        engine.idprop_set(ctl, "gain", serde_json::json!(0.5))?;

        // 1. Material with Emission Strength keyed via numeric socket index inputs[1] (0.1 @ f1 -> 0.8 @ f50).
        let mat_emit = engine.create(Kind::Material, "EmitMat")?;
        engine.set_bool(mat_emit, "use_nodes", true)?;
        let nt_emit = engine.node_tree(mat_emit)?.unwrap();
        for node in engine.collection_items(nt_emit, "nodes")? {
            if engine.value(node)?.string("idname") != "ShaderNodeOutputMaterial" {
                engine.remove_node(nt_emit, node)?;
            }
        }
        let out_emit = engine.collection_items(nt_emit, "nodes")?[0];
        let emit_node = engine.create_node(nt_emit, "ShaderNodeEmission", "Emission")?;
        let _col_sock =
            engine.create_input_socket(emit_node, "NodeSocketColor", "Color", "Color")?;
        let str_sock =
            engine.create_input_socket(emit_node, "NodeSocketFloat", "Strength", "Strength")?;
        let emit_out =
            engine.create_output_socket(emit_node, "NodeSocketShader", "Emission", "Emission")?;
        let surface_in = engine.collection_items(out_emit, "inputs")?[0];
        engine.create_link(nt_emit, emit_node, emit_out, out_emit, surface_in)?;
        engine.set_socket_float(str_sock, 0.1)?;
        engine.keyframe_insert(
            nt_emit,
            "nodes[\"Emission\"].inputs[1].default_value",
            0,
            Some(1.0),
        )?;
        engine.set_socket_float(str_sock, 0.8)?;
        engine.keyframe_insert(
            nt_emit,
            "nodes[\"Emission\"].inputs[1].default_value",
            0,
            Some(50.0),
        )?;
        let cube_mesh = engine.ptr(cube, "data")?.unwrap();
        engine.clear_materials(cube_mesh)?;
        engine.append_material(cube_mesh, mat_emit)?;

        // 2. Material with keyed ShaderNodeValue, keyed Base Color RGBA, frame/60 driver, and TRANSFORMS*SINGLE_PROP driver.
        let mat_multi = engine.create(Kind::Material, "MultiMat")?;
        engine.set_bool(mat_multi, "use_nodes", true)?;
        let nt_multi = engine.node_tree(mat_multi)?.unwrap();
        let bsdf = engine
            .collection_items(nt_multi, "nodes")?
            .into_iter()
            .find(|&n| engine.value(n).unwrap().string("idname") == "ShaderNodeBsdfPrincipled")
            .unwrap();
        let bsdf_inputs = engine.collection_items(bsdf, "inputs")?;
        let base_color = bsdf_inputs
            .iter()
            .copied()
            .find(|&s| engine.value(s).unwrap().string("name") == "Base Color")
            .unwrap();
        let roughness = bsdf_inputs
            .iter()
            .copied()
            .find(|&s| engine.value(s).unwrap().string("name") == "Roughness")
            .unwrap();
        let emit_str = bsdf_inputs
            .iter()
            .copied()
            .find(|&s| engine.value(s).unwrap().string("name") == "Emission Strength")
            .unwrap();

        engine.set_vec(base_color, "default_value", &[0.1, 0.2, 0.9, 1.0])?;
        engine.keyframe_insert(base_color, "default_value", -1, Some(1.0))?;
        engine.set_vec(base_color, "default_value", &[0.9, 0.4, 0.1, 1.0])?;
        engine.keyframe_insert(base_color, "default_value", -1, Some(50.0))?;

        let val_node = engine.create_node(nt_multi, "ShaderNodeValue", "Value")?;
        let val_out = engine.create_output_socket(val_node, "NodeSocketFloat", "Value", "Value")?;
        engine.set_socket_float(val_out, 0.25)?;
        engine.keyframe_insert(
            nt_multi,
            "nodes[\"Value\"].outputs[0].default_value",
            0,
            Some(1.0),
        )?;
        engine.set_socket_float(val_out, 1.75)?;
        engine.keyframe_insert(val_out, "default_value", -1, Some(50.0))?;

        let drv_frame = engine.driver_add(emit_str, "default_value", 0)?[0];
        engine.driver_set_expression(drv_frame, "frame / 60")?;

        let drv_tx = engine.driver_add(roughness, "default_value", 0)?[0];
        let ch = engine.ptr(drv_tx, "driver")?.unwrap();
        let v_tx = engine.driver_variable_add(ch, "tx")?;
        engine.driver_set_variable_type_name(v_tx, "TRANSFORMS")?;
        engine.driver_set_target_id(v_tx, 0, Some(ctl))?;
        engine.driver_set_target_transform_type(v_tx, 0, "LOC_X")?;
        engine.driver_set_target_transform_space(v_tx, 0, "WORLD_SPACE")?;
        let v_g = engine.driver_variable_add(ch, "g")?;
        engine.driver_set_variable_type_name(v_g, "SINGLE_PROP")?;
        engine.driver_set_target(v_g, 0, Some(ctl), "[\"gain\"]")?;
        engine.driver_set_expression(drv_tx, "tx * g")?;

        // 3. World.node_tree Background Strength keyed 0.05 @ f1 -> 1.25 @ f50.
        let world = engine.create(Kind::World, "AnimWorld")?;
        engine.set_bool(world, "use_nodes", true)?;
        engine.set_ptr(scene, "world", Some(world))?;
        let wnt = engine.node_tree(world)?.unwrap();
        let bg = engine
            .collection_items(wnt, "nodes")?
            .into_iter()
            .find(|&n| engine.value(n).unwrap().string("idname") == "ShaderNodeBackground")
            .unwrap();
        let bg_strength = engine
            .collection_items(bg, "inputs")?
            .into_iter()
            .find(|&s| engine.value(s).unwrap().string("name") == "Strength")
            .unwrap();
        engine.set_f64(bg_strength, "default_value", 0.05)?;
        engine.keyframe_insert(bg_strength, "default_value", -1, Some(1.0))?;
        engine.set_f64(bg_strength, "default_value", 1.25)?;
        engine.keyframe_insert(bg_strength, "default_value", -1, Some(50.0))?;

        // Save and reopen to verify full .blend persistence.
        let saved = engine.exact_save().to_vec();
        let mut reopened = NativeEngine::from_bytes(&saved)?;

        for (f, exp_emit, exp_val, exp_col, exp_drv, exp_rough, exp_world) in [
            (
                1,
                0.1_f32,
                0.25_f32,
                [0.1_f32, 0.2, 0.9, 1.0],
                1.0 / 60.0,
                0.2_f32,
                0.05_f32,
            ),
            (
                30,
                0.543_f32,
                1.19_f32,
                [0.5_f32, 0.3, 0.4, 1.0],
                0.5_f32,
                0.555_f32,
                0.76_f32,
            ),
            (
                50,
                0.8_f32,
                1.75_f32,
                [0.9_f32, 0.4, 0.1, 1.0],
                50.0 / 60.0,
                0.8_f32,
                1.25_f32,
            ),
            (
                60,
                0.8_f32,
                1.75_f32,
                [0.9_f32, 0.4, 0.1, 1.0],
                1.0_f32,
                0.8_f32,
                1.25_f32,
            ),
        ] {
            reopened.frame_set(f)?;
            let m1 = reopened.find(Kind::Material, "EmitMat")?;
            let t1 = reopened.node_tree(m1)?.unwrap();
            let s1 = reopened
                .animated_values(
                    t1,
                    "nodes[\"Emission\"].inputs[\"Strength\"].default_value",
                    1,
                )?
                .unwrap()[0]
                .unwrap();
            let s1_idx = reopened
                .animated_values(t1, "nodes[\"Emission\"].inputs[1].default_value", 1)?
                .unwrap()[0]
                .unwrap();
            assert!((s1 - s1_idx).abs() < 1e-6);
            if matches!(f, 1 | 50 | 60) {
                assert!((s1 - exp_emit).abs() < 1e-5, "f={f} emit={s1}");
            } else {
                assert!(s1 > 0.15 && s1 < 0.75, "f={f} interpolated emit={s1}");
            }

            let m2 = reopened.find(Kind::Material, "MultiMat")?;
            let t2 = reopened.node_tree(m2)?.unwrap();
            let v_read = reopened
                .animated_values(t2, "nodes[\"Value\"].outputs[\"Value\"].default_value", 1)?
                .unwrap()[0]
                .unwrap();
            let c_read: Vec<f32> = reopened
                .animated_values(
                    t2,
                    "nodes[\"Principled BSDF\"].inputs[\"Base Color\"].default_value",
                    4,
                )?
                .unwrap()
                .into_iter()
                .map(Option::unwrap)
                .collect();
            let d_read = reopened
                .animated_values(
                    t2,
                    "nodes[\"Principled BSDF\"].inputs[\"Emission Strength\"].default_value",
                    1,
                )?
                .unwrap()[0]
                .unwrap();
            let r_read = reopened
                .animated_values(
                    t2,
                    "nodes[\"Principled BSDF\"].inputs[\"Roughness\"].default_value",
                    1,
                )?
                .unwrap()[0]
                .unwrap();
            assert!((d_read - exp_drv).abs() < 1e-5, "f={f} drv={d_read}");
            if matches!(f, 1 | 50 | 60) {
                assert!((v_read - exp_val).abs() < 1e-5, "f={f} val={v_read}");
                assert!((r_read - exp_rough).abs() < 1e-5, "f={f} rough={r_read}");
                for i in 0..4 {
                    assert!(
                        (c_read[i] - exp_col[i]).abs() < 1e-5,
                        "f={f} col[{i}]={}",
                        c_read[i]
                    );
                }
            } else {
                let _ = (exp_val, exp_col, exp_rough, exp_world);
                assert!(v_read > 0.3 && v_read < 1.7);
                assert!(r_read > 0.22 && r_read < 0.78);
            }

            // Verify BSG1 evaluated MaterialGraph and World shader hashes & parameters update per frame!
            let bsg = crate::scene::rebuild(&reopened.snapshot()).unwrap();
            let emit_graph = bsg
                .materials
                .values()
                .find(|g| g.nodes.values().any(|n| n.ty == "emission"))
                .expect("emission material in BSG1");
            let emit_node_bsg = emit_graph
                .nodes
                .values()
                .find(|n| n.ty == "emission")
                .unwrap();
            assert_eq!(
                emit_node_bsg.params.get("strength"),
                Some(&ShaderValue::F32(s1))
            );
            let world_bytes = bsg
                .resources
                .bytes(bsg.world.shader)
                .expect("world shader slab");
            let strings_h: [u8; 32] = world_bytes[32..64].try_into().unwrap();
            let strings_bytes = bsg.resources.bytes(strings_h).expect("world strings slab");
            let world_graph =
                ba_data_abi::scene_graph::MaterialGraph::decode(world_bytes, strings_bytes).unwrap();
            let bg_node = world_graph
                .nodes
                .values()
                .find(|n| n.ty == "background_shader")
                .unwrap();
            if matches!(f, 1 | 50 | 60) {
                assert_eq!(
                    bg_node.params.get("strength"),
                    Some(&ShaderValue::F32(exp_world))
                );
            }
        }
        Ok(())
    }

    #[test]
    fn adaptive_sampling_and_dither_roundtrip_blend_to_cycles_profile() -> Result<()> {
        use std::process::Command;

        let mut engine = NativeEngine::from_bytes(
            &ResetSpec {
                factory: true,
                ..Default::default()
            }
            .encode()?,
        )?;
        let scene = engine.active_scene()?;
        assert_eq!(
            engine.get_json(scene, "cycles.use_adaptive_sampling")?,
            serde_json::json!(true)
        );
        assert_eq!(
            engine.get_json(scene, "cycles.adaptive_threshold")?,
            serde_json::json!(0.01)
        );
        assert_eq!(
            engine.get_json(scene, "cycles.adaptive_min_samples")?,
            serde_json::json!(0)
        );
        engine.set_json(
            scene,
            "cycles.use_adaptive_sampling",
            serde_json::json!(true),
        )?;
        engine.set_json(scene, "cycles.adaptive_threshold", serde_json::json!(0.02))?;
        engine.set_json(scene, "cycles.adaptive_min_samples", serde_json::json!(16))?;
        engine.set_json(scene, "render.dither_intensity", serde_json::json!(1.25))?;

        let reopened = NativeEngine::from_bytes(engine.exact_save())?;
        let sc_re = reopened.active_scene()?;
        assert_eq!(
            reopened.get_json(sc_re, "cycles.use_adaptive_sampling")?,
            serde_json::json!(true)
        );
        assert_eq!(
            reopened.get_json(sc_re, "cycles.adaptive_threshold")?,
            serde_json::json!(0.02)
        );
        assert_eq!(
            reopened.get_json(sc_re, "cycles.adaptive_min_samples")?,
            serde_json::json!(16)
        );
        let bsg_on = crate::scene::rebuild(&reopened.snapshot()).unwrap();
        assert!(
            bsg_on.provenance.contains("\ncycles-v2 1 0.02 16 1.25"),
            "provenance={:?}",
            bsg_on.provenance
        );

        let mut off_engine = NativeEngine::from_bytes(reopened.exact_save())?;
        let sc_off = off_engine.active_scene()?;
        off_engine.set_json(
            sc_off,
            "cycles.use_adaptive_sampling",
            serde_json::json!(false),
        )?;
        off_engine.set_json(sc_off, "cycles.adaptive_threshold", serde_json::json!(0.01))?;
        off_engine.set_json(sc_off, "cycles.adaptive_min_samples", serde_json::json!(0))?;
        off_engine.set_json(sc_off, "render.dither_intensity", serde_json::json!(0.0))?;
        let bsg_off = crate::scene::rebuild(&off_engine.snapshot()).unwrap();
        assert!(
            !bsg_off.provenance.contains("\ncycles-v2 "),
            "provenance={:?}",
            bsg_off.provenance
        );

        // Compile and run the C++ CyclesProfile::read against both provenances and a legacy BSG1 header.
        let dir = tempfile::tempdir()?;
        let cpp = dir.path().join("check_profile.cpp");
        let bin = dir
            .path()
            .join(format!("check_profile{}", std::env::consts::EXE_SUFFIX));
        let worker_dir =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../native/ba-cycles-worker");
        std::fs::write(
            &cpp,
            r#"#include "cycles_profile.h"
#include <cassert>
#include <cmath>
#include <string>

int main(int argc, char **argv) {
  assert(argc == 3);
  const auto p_raw = ba::CyclesProfile::read("ba-core native");
  assert(!p_raw.adaptive_sampling);
  assert(std::fabs(p_raw.adaptive_threshold - 0.01f) < 1e-6f);
  assert(p_raw.adaptive_min_samples == 0);
  assert(p_raw.dither == 0.0f);

  const auto p_on = ba::CyclesProfile::read(argv[1]);
  assert(p_on.adaptive_sampling);
  assert(std::fabs(p_on.adaptive_threshold - 0.02f) < 1e-6f);
  assert(p_on.adaptive_min_samples == 16);
  assert(std::fabs(p_on.dither - 1.25f) < 1e-6f);

  const auto p_off = ba::CyclesProfile::read(argv[2]);
  assert(!p_off.adaptive_sampling);
  assert(std::fabs(p_off.adaptive_threshold - 0.01f) < 1e-6f);
  assert(p_off.adaptive_min_samples == 0);
  assert(p_off.dither == 0.0f);
  return 0;
}
"#,
        )?;
        let cxx = std::env::var_os("CXX").unwrap_or_else(|| {
            if cfg!(target_env = "msvc") {
                "cl".into()
            } else {
                "c++".into()
            }
        });
        let mut cmd = Command::new(cxx);
        cmd.current_dir(dir.path());
        if cfg!(target_env = "msvc") {
            cmd.args(["/EHsc", "/std:c++20"])
                .arg(format!("/I{}", worker_dir.display()))
                .arg(format!("/Fe:{}", bin.display()))
                .arg(&cpp);
        } else {
            cmd.args(["-std=c++20"])
                .arg(format!("-I{}", worker_dir.display()))
                .arg(&cpp)
                .arg("-o")
                .arg(&bin);
        }
        assert!(
            cmd.status()?.success(),
            "failed to compile CyclesProfile C++ roundtrip check"
        );
        assert!(
            Command::new(&bin)
                .arg(&bsg_on.provenance)
                .arg(&bsg_off.provenance)
                .status()?
                .success(),
            "CyclesProfile::read C++ roundtrip assertion failed"
        );
        Ok(())
    }
}
