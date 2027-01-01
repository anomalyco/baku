//! Persistent writer overlay state, fluid materialization into `NativeEngine`
//! and bit-exact snapshot merging for direct-engine scenes.

use super::shim_err;
use crate::{BaStatus, Document, Result, engine, film, invalid};
use ba_blend::writer::Scene as WriterScene;
use ba_core::dom::{
    Handle, Kind, MeshAttributeDomain, MeshAttributeType, MeshAttributeValues, NativeEngine,
    ShimError,
};
use ba_fluid_gpu::FluidError;
use ba_scene_graph::Snapshot;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, Mutex};

/// Whether an overlay materialization failure is an invalid cached/requested state or an
/// internal engine failure that may succeed on retry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverlayErrorKind {
    InvalidState,
    Internal,
}

/// Opaque snapshot of the materialized overlay objects and material cache.
#[derive(Clone, Default)]
pub struct EngineOverlayState {
    pub(crate) materialized_key: Option<(u64, u64, u32)>,
    pub(crate) materialized_objects: Vec<String>,
    pub(crate) materialized_materials: HashMap<(u64, u32), String>,
    pub(crate) materialized_mat_indices: HashMap<String, usize>,
    pub(crate) materialized_mesh_materials: HashMap<String, Vec<String>>,
}

/// Legacy writer side-channel state attached to an engine-backed scene.
#[derive(Clone, Default)]
pub struct EngineOverlay {
    pub(crate) doc: Option<Arc<Document>>,
    pub(crate) obj_map: HashMap<Handle, u32>,
    pub(crate) mat_map: HashMap<Handle, u32>,
    pub(crate) overlay_to_engine_mat: HashMap<u32, String>,
    pub(crate) liquid_sources_gen: u64,
    pub(crate) liquid_turn_prepared: bool,
    pub(crate) prev_liquids: Vec<Arc<Mutex<crate::liquid::Source>>>,
    pub(crate) snow_sources_gen: u64,
    pub(crate) snow_turn_prepared: bool,
    pub(crate) prev_snow: Vec<Arc<Mutex<crate::snow::Source>>>,
    pub(crate) default_snow_cache_dir: Option<std::path::PathBuf>,
    pub(crate) garment_turn_prepared: bool,
    pub(crate) prev_garments: Vec<Arc<Mutex<crate::garment::Source>>>,
    pub(crate) materialized_key: Option<(u64, u64, u32)>,
    pub(crate) materialized_objects: Vec<String>,
    pub(crate) materialized_materials: HashMap<(u64, u32), String>,
    pub(crate) materialized_mat_indices: HashMap<String, usize>,
    pub(crate) materialized_mesh_materials: HashMap<String, Vec<String>>,
    /// Derived cache of sampled deforming mesh/actor tracks keyed by
    /// `(authored_rev, object_id, is_actor) -> (last_frame, track)` so coupled
    /// `s.snow` + `s.liquid` calls share one timeline evaluation.
    pub(crate) sampled_deforming_cache:
        HashMap<(u64, u32, bool), (u32, Arc<crate::actor::SampledDeformingMesh>)>,
}

#[derive(Clone)]
pub struct EngineOverlayCheckpoint {
    pub(crate) doc: Option<Arc<Document>>,
    pub(crate) obj_map: HashMap<Handle, u32>,
    pub(crate) mat_map: HashMap<Handle, u32>,
    pub(crate) overlay_to_engine_mat: HashMap<u32, String>,
    pub(crate) liquid_sources_gen: u64,
    pub(crate) liquid_turn_prepared: bool,
    pub(crate) prev_liquids: Vec<Arc<Mutex<crate::liquid::Source>>>,
    pub(crate) snow_sources_gen: u64,
    pub(crate) snow_turn_prepared: bool,
    pub(crate) prev_snow: Vec<Arc<Mutex<crate::snow::Source>>>,
    pub(crate) default_snow_cache_dir: Option<std::path::PathBuf>,
    pub(crate) garment_turn_prepared: bool,
    pub(crate) prev_garments: Vec<Arc<Mutex<crate::garment::Source>>>,
    pub(crate) materialized_key: Option<(u64, u64, u32)>,
    pub(crate) materialized_objects: Vec<String>,
    pub(crate) materialized_materials: HashMap<(u64, u32), String>,
    pub(crate) materialized_mat_indices: HashMap<String, usize>,
    pub(crate) materialized_mesh_materials: HashMap<String, Vec<String>>,
}

impl EngineOverlay {
    pub fn is_empty(&self) -> bool {
        self.doc.is_none()
            && self.obj_map.is_empty()
            && self.mat_map.is_empty()
            && self.materialized_objects.is_empty()
    }

    pub fn has_liquids(&self) -> bool {
        self.doc
            .as_ref()
            .is_some_and(|doc| !doc.film.liquids.is_empty())
    }

    pub fn has_snow(&self) -> bool {
        self.doc
            .as_ref()
            .is_some_and(|doc| !doc.film.snow.is_empty())
    }

    /// Default root directory used for `.bsnow` caches when a script calls
    /// `s.snow(...)` without an explicit `cache` directory.
    pub fn set_default_snow_cache_dir(&mut self, dir: Option<std::path::PathBuf>) {
        self.default_snow_cache_dir = dir;
    }

    pub fn default_snow_cache_dir(&self) -> Option<&std::path::Path> {
        self.default_snow_cache_dir.as_deref()
    }

    pub(crate) fn garments(&self) -> Vec<Arc<Mutex<crate::garment::Source>>> {
        self.doc
            .as_ref()
            .map(|doc| doc.film.garments.clone())
            .unwrap_or_default()
    }

    /// Whether garments, cloth or soft bodies take the place of meshes.
    pub fn has_garments(&self) -> bool {
        !self.dressing().is_empty()
    }

    pub(crate) fn dressing(&self) -> crate::garment::Dressing {
        self.doc
            .as_ref()
            .map(|doc| crate::garment::Dressing {
                garments: doc.film.garments.clone(),
                cloths: doc.film.cloths.clone(),
            })
            .unwrap_or_default()
    }

    /// Whether the scene holds a live simulation no frame cache can carry to a
    /// sequence or a farm worker: rain, a replayed take or smoke.
    pub fn has_uncacheable_sims(&self) -> bool {
        self.doc.as_ref().is_some_and(|doc| {
            !doc.film.smoke.is_empty()
                || doc.film.liquids.iter().any(|source| {
                    !source
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .is_gpu_liquid()
                })
        })
    }

    pub fn has_materialized_objects(&self) -> bool {
        !self.materialized_objects.is_empty()
    }

    pub fn fluid_source_count(&self) -> usize {
        self.doc
            .as_ref()
            .map_or(0, |doc| doc.film.liquids.len())
    }

    pub fn snow_source_count(&self) -> usize {
        self.doc.as_ref().map_or(0, |doc| doc.film.snow.len())
    }

    pub fn garment_source_count(&self) -> usize {
        self.doc.as_ref().map_or(0, |doc| doc.film.garments.len())
    }

    pub fn smoke_source_count(&self) -> usize {
        self.doc.as_ref().map_or(0, |doc| doc.film.smoke.len())
    }

    pub fn total_liquid_sim_steps(&self) -> u64 {
        let Some(doc) = &self.doc else {
            return 0;
        };
        doc.film
            .liquids
            .iter()
            .map(|source| {
                source
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .sim_steps()
            })
            .fold(0u64, u64::saturating_add)
    }

    pub fn total_snow_sim_steps(&self) -> u64 {
        let Some(doc) = &self.doc else {
            return 0;
        };
        doc.film
            .snow
            .iter()
            .map(|source| {
                source
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .sim_steps()
            })
            .fold(0u64, u64::saturating_add)
    }

    pub fn total_garment_sim_steps(&self) -> u64 {
        self.garments()
            .iter()
            .map(|source| {
                source
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .solved()
            })
            .fold(0u64, u64::saturating_add)
    }

    pub fn save_materialized_state(&self) -> EngineOverlayState {
        EngineOverlayState {
            materialized_key: self.materialized_key,
            materialized_objects: self.materialized_objects.clone(),
            materialized_materials: self.materialized_materials.clone(),
            materialized_mat_indices: self.materialized_mat_indices.clone(),
            materialized_mesh_materials: self.materialized_mesh_materials.clone(),
        }
    }

    pub fn restore_materialized_state(&mut self, state: EngineOverlayState) {
        self.materialized_key = state.materialized_key;
        self.materialized_objects = state.materialized_objects;
        self.materialized_materials = state.materialized_materials;
        self.materialized_mat_indices = state.materialized_mat_indices;
        self.materialized_mesh_materials = state.materialized_mesh_materials;
    }

    pub fn checkpoint(&self) -> EngineOverlayCheckpoint {
        EngineOverlayCheckpoint {
            doc: self.doc.clone(),
            obj_map: self.obj_map.clone(),
            mat_map: self.mat_map.clone(),
            overlay_to_engine_mat: self.overlay_to_engine_mat.clone(),
            liquid_sources_gen: self.liquid_sources_gen,
            liquid_turn_prepared: self.liquid_turn_prepared,
            prev_liquids: self.prev_liquids.clone(),
            snow_sources_gen: self.snow_sources_gen,
            snow_turn_prepared: self.snow_turn_prepared,
            prev_snow: self.prev_snow.clone(),
            default_snow_cache_dir: self.default_snow_cache_dir.clone(),
            garment_turn_prepared: self.garment_turn_prepared,
            prev_garments: self.prev_garments.clone(),
            materialized_key: self.materialized_key,
            materialized_objects: self.materialized_objects.clone(),
            materialized_materials: self.materialized_materials.clone(),
            materialized_mat_indices: self.materialized_mat_indices.clone(),
            materialized_mesh_materials: self.materialized_mesh_materials.clone(),
        }
    }

    pub fn restore(&mut self, checkpoint: impl std::borrow::Borrow<EngineOverlayCheckpoint>) {
        let checkpoint = checkpoint.borrow();
        self.doc = checkpoint.doc.clone();
        self.obj_map = checkpoint.obj_map.clone();
        self.mat_map = checkpoint.mat_map.clone();
        self.overlay_to_engine_mat = checkpoint.overlay_to_engine_mat.clone();
        self.liquid_sources_gen = checkpoint.liquid_sources_gen;
        self.liquid_turn_prepared = checkpoint.liquid_turn_prepared;
        self.prev_liquids = checkpoint.prev_liquids.clone();
        self.snow_sources_gen = checkpoint.snow_sources_gen;
        self.snow_turn_prepared = checkpoint.snow_turn_prepared;
        self.prev_snow = checkpoint.prev_snow.clone();
        self.default_snow_cache_dir = checkpoint.default_snow_cache_dir.clone();
        self.garment_turn_prepared = checkpoint.garment_turn_prepared;
        self.prev_garments = checkpoint.prev_garments.clone();
        self.materialized_key = checkpoint.materialized_key;
        self.materialized_objects = checkpoint.materialized_objects.clone();
        self.materialized_materials = checkpoint.materialized_materials.clone();
        self.materialized_mat_indices = checkpoint.materialized_mat_indices.clone();
        self.materialized_mesh_materials = checkpoint.materialized_mesh_materials.clone();
        self.sampled_deforming_cache.clear();
    }

    pub(crate) fn ensure_doc(&mut self) -> &mut Document {
        Arc::make_mut(self.doc.get_or_insert_with(|| Arc::new(Document::default())))
    }

    pub(crate) fn begin_turn(&mut self) {
        self.liquid_turn_prepared = false;
        self.prev_liquids.clear();
        self.snow_turn_prepared = false;
        self.prev_snow.clear();
        self.garment_turn_prepared = false;
        self.prev_garments.clear();
    }

    pub(crate) fn end_turn(&mut self) {
        self.liquid_turn_prepared = false;
        self.prev_liquids.clear();
        self.snow_turn_prepared = false;
        self.prev_snow.clear();
        self.garment_turn_prepared = false;
        self.prev_garments.clear();
    }

    pub(crate) fn prepare_liquid_turn(&mut self) {
        if self.liquid_turn_prepared {
            return;
        }
        let previous = self
            .doc
            .as_mut()
            .map(|doc| std::mem::take(&mut Arc::make_mut(doc).film.liquids))
            .unwrap_or_default();
        self.prev_liquids = previous;
        self.liquid_turn_prepared = true;
    }

    pub(crate) fn prepare_snow_turn(&mut self) {
        if self.snow_turn_prepared {
            return;
        }
        let previous = self
            .doc
            .as_mut()
            .map(|doc| std::mem::take(&mut Arc::make_mut(doc).film.snow))
            .unwrap_or_default();
        self.prev_snow = previous;
        self.snow_turn_prepared = true;
    }

    /// Takes the garments of the last run aside, to be continued where the
    /// script declares the same ones again.
    pub(crate) fn prepare_garment_turn(&mut self) {
        if self.garment_turn_prepared {
            return;
        }
        self.prev_garments = self
            .doc
            .as_mut()
            .map(|doc| std::mem::take(&mut Arc::make_mut(doc).film.garments))
            .unwrap_or_default();
        self.garment_turn_prepared = true;
    }

    /// Undoes `prepare_garment_turn` when the first declaration failed.
    pub(crate) fn cancel_garment_turn(&mut self) {
        let previous = std::mem::take(&mut self.prev_garments);
        if let Some(doc) = &mut self.doc {
            Arc::make_mut(doc).film.garments = previous;
        }
        self.garment_turn_prepared = false;
    }
}

pub(crate) fn remove_object_and_orphan_mesh(engine: &mut NativeEngine, name: &str) -> Result {
    let Ok(object) = engine.find(Kind::Object, name) else {
        return Ok(());
    };
    let data = engine.ptr(object, "data").map_err(shim_err)?;
    engine.remove_object_unlinking(object).map_err(shim_err)?;
    if let Some(mesh) = data {
        let kind = engine.kind(mesh).map_err(shim_err)?;
        if matches!(kind, Kind::Mesh | Kind::PointCloud) {
            let users = engine.value(mesh).map_err(shim_err)?.int("id.us");
            if users == 0 {
                engine.remove(mesh).map_err(shim_err)?;
            }
            if kind == Kind::PointCloud {
                cleanup_unused_ballistic_sphere_protos(engine);
            }
        }
    }
    Ok(())
}

fn ensure_ballistic_sphere_proto(engine: &mut NativeEngine) -> ba_core::dom::Result<String> {
    use ba_fluid_gpu::mesher::{
        BALLISTIC_SPHERE_PROTO_MESH, BALLISTIC_SPHERE_PROTO_PROP,
        smooth_ballistic_sphere_template,
    };
    for suffix in 0u32.. {
        let candidate = if suffix == 0 {
            BALLISTIC_SPHERE_PROTO_MESH.to_owned()
        } else {
            format!("{BALLISTIC_SPHERE_PROTO_MESH}.{suffix:03}")
        };
        if engine.find(Kind::Object, &candidate).is_ok() {
            continue;
        }
        if let Ok(existing) = engine.find(Kind::Mesh, &candidate) {
            let owned = engine
                .idprop_get(existing, BALLISTIC_SPHERE_PROTO_PROP)
                .ok()
                .and_then(|v| v.as_i64())
                == Some(1);
            let local = engine
                .value(existing)
                .is_ok_and(|v| v.ptr("id.lib") == 0);
            if owned && local {
                return Ok(candidate);
            }
            continue;
        }
        let tpl = smooth_ballistic_sphere_template();
        let face_count = tpl.indices.len() / 3;
        let geom = ba_core::dom::mesh::MeshGeometry {
            positions: tpl.positions.clone(),
            edges: tpl.edges.clone(),
            face_offsets: (0..=face_count).map(|i| (i * 3) as i32).collect(),
            corner_verts: tpl.indices.iter().map(|&i| i as i32).collect(),
            uvs: Vec::new(),
            material_indices: vec![0; face_count],
            sharp_face: vec![false; face_count],
            sharp_edge: vec![false; tpl.edges.len()],
        };
        let mesh = engine.create(Kind::Mesh, &candidate)?;
        let init = (|| -> ba_core::dom::Result<String> {
            engine.mesh_replace(mesh, &geom)?;
            engine.mesh_attribute_set(
                mesh,
                "custom_normal",
                MeshAttributeDomain::Point,
                MeshAttributeType::FloatVector,
                MeshAttributeValues::Floats(tpl.positions.as_flattened()),
            )?;
            engine.set_json(mesh, "use_fake_user", serde_json::json!(true))?;
            engine.idprop_set(mesh, BALLISTIC_SPHERE_PROTO_PROP, serde_json::json!(1))?;
            Ok(engine.value(mesh)?.id_name().to_owned())
        })();
        return match init {
            Ok(name) => Ok(name),
            Err(error) => {
                let _ = engine.remove(mesh);
                Err(error)
            }
        };
    }
    Err(ShimError::invalid(
        "could not allocate a unique ballistic sphere prototype mesh name",
    ))
}

fn cleanup_unused_ballistic_sphere_protos(engine: &mut NativeEngine) {
    use ba_fluid_gpu::mesher::BALLISTIC_SPHERE_PROTO_PROP;
    let mut referenced = BTreeSet::new();
    for pc in engine.items(Kind::PointCloud) {
        if let Ok(bytes) = engine.idprop_get_bytes(pc, NativeEngine::INSTANCE_MESH_PROP) {
            let raw = bytes.split(|&b| b == 0).next().unwrap_or(&bytes);
            if let Ok(name) = std::str::from_utf8(raw)
                && !name.is_empty()
            {
                referenced.insert(name.to_owned());
            }
        }
    }
    let objects = engine.items(Kind::Object);
    for mesh in engine.items(Kind::Mesh) {
        let owned = engine
            .idprop_get(mesh, BALLISTIC_SPHERE_PROTO_PROP)
            .ok()
            .and_then(|v| v.as_i64())
            == Some(1);
        if !owned {
            continue;
        }
        let Ok(value) = engine.value(mesh) else {
            continue;
        };
        if value.ptr("id.lib") != 0 || referenced.contains(value.id_name()) {
            continue;
        }
        if objects
            .iter()
            .any(|&ob| engine.value(ob).is_ok_and(|v| v.ptr("data") == mesh.old()))
        {
            continue;
        }
        let _ = engine.set_json(mesh, "use_fake_user", serde_json::json!(false));
        let _ = engine.remove(mesh);
    }
}

fn writer_mesh_geometry(
    geometry: &ba_blend::writer::Geometry,
) -> ba_core::dom::Result<ba_core::dom::mesh::MeshGeometry> {
    let face_count = geometry.face_offsets.len().saturating_sub(1);
    if face_count == 0 || geometry.positions.is_empty() {
        return Err(ShimError::invalid("fluid mesh is empty"));
    }
    Ok(ba_core::dom::mesh::MeshGeometry {
        positions: geometry.positions.clone(),
        edges: geometry.edges.clone(),
        face_offsets: geometry.face_offsets.clone(),
        corner_verts: geometry.corner_verts.clone(),
        uvs: geometry.uvs.clone(),
        material_indices: Vec::new(),
        sharp_face: vec![false; face_count],
        sharp_edge: Vec::new(),
    })
}

type SampledLiquids = (
    ba_blend::writer::Scene,
    Vec<(usize, Vec<[f32; 3]>)>,
    Vec<(usize, &'static str, Vec<[f32; 4]>)>,
    Vec<film::BallisticCloud>,
);

/// Classify an error from appending a liquid source at a frame. Corrupt or out-of-range
/// cache and sequence data is an invalid state; GPU execution, capacity and cancellation
/// failures stay internal so callers may retry them.
fn classify_append_error(error: &anyhow::Error) -> OverlayErrorKind {
    match error.downcast_ref::<FluidError>() {
        Some(
            FluidError::GpuExecution(_)
            | FluidError::GpuUnavailable(_)
            | FluidError::MemoryBudgetExceeded { .. }
            | FluidError::BufferOverflow { .. }
            | FluidError::Cancelled,
        ) => OverlayErrorKind::Internal,
        Some(_) | None => OverlayErrorKind::InvalidState,
    }
}

/// Sample the overlay's liquid sources at `frame` without touching engine state.
fn sample_overlay_liquids(
    engine: &NativeEngine,
    overlay: &EngineOverlay,
    frame: u32,
    err_kind: &mut Option<OverlayErrorKind>,
) -> Result<SampledLiquids> {
    let doc = overlay
        .doc
        .as_ref()
        .ok_or_else(|| invalid("overlay has no liquid document"))?;
    let active_scene = engine.active_scene().map_err(shim_err)?;
    let camera_location = match engine.ptr(active_scene, "camera").map_err(shim_err)? {
        Some(camera) => {
            let value = engine
                .get_json(camera, "location")
                .map_err(shim_err)?;
            let array = value
                .as_array()
                .ok_or_else(|| invalid("active camera location is not an array"))?;
            if array.len() < 3 {
                return Err(invalid("active camera location has fewer than 3 components"));
            }
            [
                array[0]
                    .as_f64()
                    .ok_or_else(|| invalid("active camera location is not numeric"))?
                    as f32,
                array[1]
                    .as_f64()
                    .ok_or_else(|| invalid("active camera location is not numeric"))?
                    as f32,
                array[2]
                    .as_f64()
                    .ok_or_else(|| invalid("active camera location is not numeric"))?
                    as f32,
            ]
        }
        None => [0.0; 3],
    };
    let mut base = WriterScene {
        materials: doc.scene.materials.clone(),
        ..Default::default()
    };
    base.camera.location = camera_location;
    let liquids = doc.film.liquids.clone();
    let mut sample = film::Sample {
        scene: Cow::Owned(base),
        normals: Vec::new(),
        rain: Vec::new(),
        velocity: HashMap::new(),
        snow_mist: Vec::new(),
        split_ballistic: true,
        ballistic_clouds: Vec::new(),
    };
    for (index, source) in liquids.iter().enumerate() {
        let mut guard = source
            .lock()
            .map_err(|_| (BaStatus::Engine, "fluid source poisoned".to_owned()))?;
        guard.append(frame, index, &mut sample).map_err(|error| {
            *err_kind = Some(classify_append_error(&error));
            crate::engine(error)
        })?;
    }
    let film::Sample {
        scene,
        normals,
        rain,
        ballistic_clouds,
        ..
    } = sample;
    Ok((scene.into_owned(), normals, rain, ballistic_clouds))
}

#[cfg(feature = "test-hooks")]
thread_local! {
    static OVERLAY_MATERIALIZE_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(feature = "test-hooks")]
pub fn overlay_materialize_calls() -> u64 {
    OVERLAY_MATERIALIZE_CALLS.with(std::cell::Cell::get)
}

pub(crate) fn materialize_overlay_to_engine(
    engine: &mut NativeEngine,
    overlay: &mut EngineOverlay,
    frame: u32,
) -> Result<bool> {
    let mut err_kind = None;
    materialize_overlay_to_engine_inner(engine, overlay, frame, &mut err_kind)
}

fn materialize_overlay_to_engine_inner(
    engine: &mut NativeEngine,
    overlay: &mut EngineOverlay,
    frame: u32,
    err_kind: &mut Option<OverlayErrorKind>,
) -> Result<bool> {
    #[cfg(feature = "test-hooks")]
    OVERLAY_MATERIALIZE_CALLS.with(|c| c.set(c.get() + 1));
    if !overlay.has_liquids() {
        if !overlay.materialized_objects.is_empty() {
            let stale = std::mem::take(&mut overlay.materialized_objects);
            for name in stale {
                remove_object_and_orphan_mesh(engine, &name)?;
            }
            overlay.materialized_key = None;
            overlay.materialized_mesh_materials.clear();
        }
        return Ok(false);
    }
    let want_key = (overlay.liquid_sources_gen, overlay.snow_sources_gen, frame);
    if overlay.materialized_key == Some(want_key)
        && overlay
            .materialized_objects
            .iter()
            .all(|name| engine.find(Kind::Object, name).is_ok())
    {
        return Ok(false);
    }
    if let Some(doc) = overlay.doc.as_ref()
        && !doc.film.liquids.is_empty()
        && !doc.film.snow.is_empty()
    {
        crate::coupling::prepare_coupled_frame(doc, frame)
            .map_err(|error| (BaStatus::Engine, format!("{error:#}")))?;
    }
    let (sample, normals, rain, ballistic_clouds) =
        sample_overlay_liquids(engine, overlay, frame, err_kind)?;

    let mut referenced: HashSet<usize> = HashSet::new();
    for mesh in &sample.meshes {
        for &material in &mesh.geometry.material_indices {
            if material < 0 {
                return Err(invalid("fluid mesh has a negative material index"));
            }
            referenced.insert(material as usize);
        }
    }
    for cloud in &ballistic_clouds {
        referenced.insert(cloud.material as usize);
    }
    let mut material_handles: HashMap<usize, Handle> = HashMap::new();
    let mut material_names: HashMap<usize, String> = HashMap::new();
    for index in referenced {
        if let Some(name) = overlay.overlay_to_engine_mat.get(&(index as u32)).cloned() {
            let handle = engine
                .find(Kind::Material, &name)
                .map_err(|_| invalid(&format!("missing engine material '{name}'")))?;
            material_handles.insert(index, handle);
            material_names.insert(index, name);
            continue;
        }
        let doc = overlay
            .doc
            .as_ref()
            .ok_or_else(|| invalid("overlay has no document"))?;
        let graph = doc
            .textures
            .graphs
            .get(&index)
            .ok_or_else(|| invalid(&format!("missing overlay material graph {index}")))?;
        let meta = doc.textures.optics_meta.get(&index).cloned();
        let engine_name = overlay
            .materialized_materials
            .get(&(index as u64, 0))
            .cloned()
            .unwrap_or_else(|| {
                doc.scene
                    .materials
                    .get(index)
                    .map(|material| material.name.clone())
                    .filter(|name| !name.is_empty())
                    .unwrap_or_else(|| format!("Liquid.{index}.Body"))
            });
        let handle = match engine.find(Kind::Material, &engine_name) {
            Ok(handle) => {
                if !overlay
                    .materialized_materials
                    .contains_key(&(index as u64, 0))
                {
                    super::shader_ops::install_material_graph(
                        engine,
                        handle,
                        graph,
                        meta.as_ref(),
                    )?;
                }
                handle
            }
            Err(_) => {
                let handle = engine
                    .create(Kind::Material, &engine_name)
                    .map_err(shim_err)?;
                super::shader_ops::install_material_graph(
                    engine,
                    handle,
                    graph,
                    meta.as_ref(),
                )?;
                handle
            }
        };
        overlay
            .materialized_materials
            .insert((index as u64, 0), engine_name.clone());
        overlay
            .materialized_mat_indices
            .insert(engine_name.clone(), index);
        material_handles.insert(index, handle);
        material_names.insert(index, engine_name);
    }

    let mut wanted: Vec<String> = Vec::with_capacity(sample.meshes.len());
    let mut mesh_materials: HashMap<String, Vec<String>> = HashMap::new();
    let outcome = engine.defer_edit_no_flush(|eng| -> ba_core::dom::Result<()> {
        for (mesh_index, object) in sample.meshes.iter().enumerate() {
            let name = object.name.clone();
            let face_count = object.geometry.face_offsets.len().saturating_sub(1);
            let mut geometry = writer_mesh_geometry(&object.geometry)?;
            if object.geometry.material_indices.len() != face_count && face_count > 0 {
                return Err(ShimError::invalid(format!(
                    "fluid mesh '{name}' material index count does not match face count"
                )));
            }
            let mut unique: Vec<usize> = Vec::new();
            let mut slot_of: HashMap<usize, i32> = HashMap::new();
            let mut remapped = Vec::with_capacity(face_count);
            for &raw in object.geometry.material_indices.iter().take(face_count) {
                if raw < 0 {
                    return Err(ShimError::invalid(format!(
                        "fluid mesh '{name}' has negative material index"
                    )));
                }
                let doc_index = raw as usize;
                if !material_handles.contains_key(&doc_index) {
                    return Err(ShimError::invalid(format!(
                        "fluid mesh '{name}' references unknown material {doc_index}"
                    )));
                }
                let slot = if let Some(&slot) = slot_of.get(&doc_index) {
                    slot
                } else {
                    let slot = i32::try_from(unique.len())
                        .map_err(|_| ShimError::invalid("too many fluid material slots"))?;
                    unique.push(doc_index);
                    slot_of.insert(doc_index, slot);
                    slot
                };
                remapped.push(slot);
            }
            geometry.material_indices = remapped;

            let existing = eng.find(Kind::Object, &name).ok();
            let (object_h, mesh_h) = match existing {
                Some(object) if super::object_kind_code(eng, object) == super::BA_OBJ_MESH => {
                    let data = eng
                        .ptr(object, "data")?
                        .ok_or_else(|| ShimError::invalid(format!("fluid object '{name}' has no mesh data")))?;
                    if eng.kind(data)? != Kind::Mesh {
                        return Err(ShimError::invalid(format!(
                            "fluid object '{name}' data is not a mesh"
                        )));
                    }
                    (object, data)
                }
                Some(_) => {
                    return Err(ShimError::invalid(format!(
                        "fluid object '{name}' already exists and is not a mesh"
                    )));
                }
                None => {
                    let mesh = eng.create(Kind::Mesh, &name)?;
                    let object = match eng.create_object(&name, Some(mesh)) {
                        Ok(object) => object,
                        Err(error) => {
                            let _ = eng.remove(mesh);
                            return Err(error);
                        }
                    };
                    (object, mesh)
                }
            };
            eng.set_json(object_h, "location", serde_json::json!([0.0, 0.0, 0.0]))?;
            eng.set_json(
                object_h,
                "rotation_euler",
                serde_json::json!([0.0, 0.0, 0.0]),
            )?;
            eng.set_json(object_h, "rotation_mode", serde_json::json!("XYZ"))?;
            eng.set_json(object_h, "scale", serde_json::json!([1.0, 1.0, 1.0]))?;

            eng.clear_materials(mesh_h)?;
            for &doc_index in &unique {
                let material = *material_handles
                    .get(&doc_index)
                    .ok_or_else(|| ShimError::invalid("missing fluid material handle"))?;
                eng.append_material(mesh_h, material)?;
            }
            eng.mesh_replace_dropping_attrs(mesh_h, &geometry)?;

            if let Some((_, values)) = normals.iter().find(|(index, _)| *index == mesh_index) {
                if values.iter().flatten().any(|value| !value.is_finite()) {
                    return Err(ShimError::invalid(format!(
                        "fluid mesh '{name}' has non-finite custom normals"
                    )));
                }
                let (domain, expected) = if values.len() == geometry.positions.len() {
                    (MeshAttributeDomain::Point, geometry.positions.len())
                } else if values.len() == geometry.corner_verts.len() {
                    (MeshAttributeDomain::Corner, geometry.corner_verts.len())
                } else {
                    return Err(ShimError::invalid(format!(
                        "fluid mesh '{name}' normal count matches neither vertices nor corners"
                    )));
                };
                if values.len() != expected {
                    return Err(ShimError::invalid(format!(
                        "fluid mesh '{name}' normal count mismatch"
                    )));
                }
                let flat: Vec<f32> = values.iter().flatten().copied().collect();
                eng.mesh_attribute_set(
                    mesh_h,
                    "custom_normal",
                    domain,
                    MeshAttributeType::FloatVector,
                    MeshAttributeValues::Floats(&flat),
                )?;
            }
            let mut shadow_disabled = false;
            for (index, label, weights) in &rain {
                if *index != mesh_index {
                    continue;
                }
                if weights.len() != geometry.positions.len()
                    || weights.iter().flatten().any(|value| !value.is_finite())
                {
                    return Err(ShimError::invalid(format!(
                        "fluid mesh '{name}' has invalid precipitation weights"
                    )));
                }
                let attribute = label.strip_prefix(".cycles.attr.").unwrap_or(label);
                if attribute.is_empty() {
                    return Err(ShimError::invalid(format!(
                        "fluid mesh '{name}' has an empty attribute label"
                    )));
                }
                let weights: Vec<f32> = weights.iter().map(|w| w[0]).collect();
                eng.mesh_attribute_set(
                    mesh_h,
                    attribute,
                    MeshAttributeDomain::Point,
                    MeshAttributeType::Float,
                    MeshAttributeValues::Floats(&weights),
                )?;
                shadow_disabled = true;
            }
            if shadow_disabled {
                eng.set_json(object_h, "visible_shadow", serde_json::json!(false))?;
            }
            let slot_names: Vec<String> = unique
                .iter()
                .map(|doc_index| {
                    material_names
                        .get(doc_index)
                        .cloned()
                        .ok_or_else(|| ShimError::invalid("missing fluid material name"))
                })
                .collect::<ba_core::dom::Result<Vec<_>>>()?;
            wanted.push(name.clone());
            mesh_materials.insert(name, slot_names);
        }
        for cloud in &ballistic_clouds {
            if cloud.spheres.is_empty() {
                continue;
            }
            if cloud.spheres.len() > i32::MAX as usize {
                return Err(ShimError::invalid(format!(
                    "fluid point cloud '{}' exceeds Blender point limit",
                    cloud.name
                )));
            }
            const OVERLAY_DROPS_OWNER: &str = "baku_fluid_ballistic_owner";
            const OVERLAY_DROPS_TAG: &str = "baku_overlay";
            let existing = eng.find(Kind::Object, &cloud.name).ok();
            let (object_h, cloud_h) = match existing {
                Some(object)
                    if super::object_kind_code(eng, object) == super::BA_OBJ_POINTCLOUD =>
                {
                    let owned = eng
                        .idprop_get(object, OVERLAY_DROPS_OWNER)
                        .ok()
                        .and_then(|v| v.as_str().map(str::to_owned))
                        .as_deref()
                        == Some(OVERLAY_DROPS_TAG);
                    if !owned {
                        return Err(ShimError::invalid(format!(
                            "fluid object '{}' already exists and is not owned by the fluid overlay",
                            cloud.name
                        )));
                    }
                    let data = eng.ptr(object, "data")?.ok_or_else(|| {
                        ShimError::invalid(format!(
                            "fluid object '{}' has no point cloud data",
                            cloud.name
                        ))
                    })?;
                    if eng.kind(data)? != Kind::PointCloud {
                        return Err(ShimError::invalid(format!(
                            "fluid object '{}' data is not a point cloud",
                            cloud.name
                        )));
                    }
                    if eng.value(data)?.int("id.us") > 1 {
                        return Err(ShimError::invalid(format!(
                            "fluid object '{}' shares point cloud data with another object",
                            cloud.name
                        )));
                    }
                    (object, data)
                }
                Some(_) => {
                    return Err(ShimError::invalid(format!(
                        "fluid object '{}' already exists and is not a point cloud",
                        cloud.name
                    )));
                }
                None => {
                    let cloud_h = eng.create(Kind::PointCloud, &cloud.name)?;
                    let object = match eng.create_object(&cloud.name, Some(cloud_h)) {
                        Ok(object) => object,
                        Err(error) => {
                            let _ = eng.remove(cloud_h);
                            return Err(error);
                        }
                    };
                    eng.idprop_set(object, OVERLAY_DROPS_OWNER, serde_json::json!(OVERLAY_DROPS_TAG))?;
                    (object, cloud_h)
                }
            };
            eng.set_json(object_h, "location", serde_json::json!([0.0, 0.0, 0.0]))?;
            eng.set_json(
                object_h,
                "rotation_euler",
                serde_json::json!([0.0, 0.0, 0.0]),
            )?;
            eng.set_json(object_h, "rotation_mode", serde_json::json!("XYZ"))?;
            eng.set_json(object_h, "scale", serde_json::json!([1.0, 1.0, 1.0]))?;
            let material = *material_handles
                .get(&(cloud.material as usize))
                .ok_or_else(|| ShimError::invalid("missing fluid material handle"))?;
            eng.clear_materials(cloud_h)?;
            eng.append_material(cloud_h, material)?;

            let count = cloud.spheres.len();
            let mut positions = Vec::with_capacity(count);
            let mut velocities = Vec::with_capacity(count);
            let mut radii = Vec::with_capacity(count);
            let mut transforms = Vec::with_capacity(count);
            for sphere in &cloud.spheres {
                positions.push(sphere.centre);
                velocities.push(sphere.velocity);
                radii.push(sphere.true_radius());
                let r = sphere.smooth_instance_radius();
                let [x, y, z] = sphere.centre;
                transforms.push([r, 0.0, 0.0, x, 0.0, r, 0.0, y, 0.0, 0.0, r, z]);
            }
            let zeros = vec![0.0f32; count];
            let mut columns: BTreeMap<&'static str, &[f32]> = BTreeMap::new();
            for (name, values) in &cloud.scalars {
                if values.len() == count {
                    columns.entry(*name).or_insert(values.as_slice());
                }
            }
            let is_mix_channel = |name: &str| {
                matches!(
                    name,
                    "mix_color_r"
                        | "mix_color_g"
                        | "mix_color_b"
                        | "mix_absorption_r"
                        | "mix_absorption_g"
                        | "mix_absorption_b"
                )
            };
            let mut written: BTreeSet<&'static str> = BTreeSet::new();
            let mut scalar_refs: Vec<(&'static str, &[f32])> = Vec::new();
            for (name, values) in [
                ("radius", radii.as_slice()),
                ("ripple", zeros.as_slice()),
                ("flow_mix", zeros.as_slice()),
            ] {
                if written.insert(name) {
                    scalar_refs.push((name, values));
                }
            }
            for (&key, &values) in &columns {
                if is_mix_channel(key) {
                    continue;
                }
                if !cloud.mixed && key.starts_with("mix_") {
                    continue;
                }
                if !cloud.foam && matches!(key, "foam_density" | "foam_edge" | "foam_age") {
                    continue;
                }
                if written.insert(key) {
                    scalar_refs.push((key, values));
                }
            }
            if cloud.foam {
                for (source, alias) in [("foam_density", "foam"), ("foam_edge", "edge_foam")] {
                    if columns.contains_key(alias) || written.contains(alias) {
                        continue;
                    }
                    if let Some(&values) = columns.get(source) {
                        written.insert(alias);
                        scalar_refs.push((alias, values));
                    }
                }
            }
            let proto_mesh = ensure_ballistic_sphere_proto(eng)?;
            eng.instance_cloud_upload(object_h, &proto_mesh, Some(&proto_mesh), &transforms)?;
            eng.pointcloud_set_attribute(
                object_h,
                "velocity",
                MeshAttributeType::FloatVector,
                MeshAttributeValues::Floats(velocities.as_flattened()),
            )?;
            for &(name, values) in &scalar_refs {
                eng.pointcloud_set_attribute(
                    object_h,
                    name,
                    MeshAttributeType::Float,
                    MeshAttributeValues::Floats(values),
                )?;
            }
            let flat_positions = positions.as_flattened();
            for name in ["flow_a", "flow_b"] {
                eng.pointcloud_set_attribute(
                    object_h,
                    name,
                    MeshAttributeType::FloatVector,
                    MeshAttributeValues::Floats(flat_positions),
                )?;
            }
            if cloud.mixed {
                for (target, channels) in [
                    ("mix_color", ["mix_color_r", "mix_color_g", "mix_color_b"]),
                    (
                        "mix_absorption",
                        ["mix_absorption_r", "mix_absorption_g", "mix_absorption_b"],
                    ),
                ] {
                    let present = channels
                        .iter()
                        .filter(|&&channel| columns.contains_key(channel))
                        .count();
                    if present == 0 {
                        continue;
                    }
                    if present != 3 {
                        return Err(ShimError::invalid(format!(
                            "incomplete scalar channels for '{target}'"
                        )));
                    }
                    let (red, green, blue) = (
                        columns[channels[0]],
                        columns[channels[1]],
                        columns[channels[2]],
                    );
                    let mut rgb = Vec::with_capacity(count * 3);
                    for index in 0..count {
                        rgb.extend_from_slice(&[red[index], green[index], blue[index]]);
                    }
                    eng.pointcloud_set_attribute(
                        object_h,
                        target,
                        MeshAttributeType::FloatVector,
                        MeshAttributeValues::Floats(&rgb),
                    )?;
                }
            }
            let mat_name = material_names
                .get(&(cloud.material as usize))
                .cloned()
                .ok_or_else(|| ShimError::invalid("missing fluid material name"))?;
            wanted.push(cloud.name.clone());
            mesh_materials.insert(cloud.name.clone(), vec![mat_name]);
        }
        Ok(())
    });
    outcome.map_err(shim_err)?;

    let wanted_set: HashSet<String> = wanted.iter().cloned().collect();
    let stale: Vec<String> = overlay
        .materialized_objects
        .iter()
        .filter(|name| !wanted_set.contains(*name))
        .cloned()
        .collect();
    for name in stale {
        remove_object_and_orphan_mesh(engine, &name)?;
    }
    overlay.materialized_objects = wanted;
    overlay.materialized_mesh_materials = mesh_materials;
    overlay.materialized_key = Some(want_key);
    Ok(true)
}

fn decode_string_slab(bytes: &[u8]) -> Result<String> {
    if bytes.len() < 8 {
        return Err((BaStatus::Engine, "truncated string slab".to_owned()));
    }
    let count = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
    if count == 0 {
        return Err((BaStatus::Engine, "empty string slab".to_owned()));
    }
    let length = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    let end = 8usize
        .checked_add(length)
        .ok_or_else(|| (BaStatus::Engine, "string slab length overflow".to_owned()))?;
    let text = bytes
        .get(8..end)
        .ok_or_else(|| (BaStatus::Engine, "truncated string slab".to_owned()))?;
    std::str::from_utf8(text)
        .map(str::to_owned)
        .map_err(|error| (BaStatus::Engine, format!("invalid string slab: {error}")))
}

fn snow_id(domain: &[u8], name: &str, ordinal: usize, salt: u32) -> ba_scene_graph::Id {
    let mut hash = blake3::Hasher::new();
    hash.update(b"ba_overlay_snow_v1");
    hash.update(domain);
    hash.update(&(ordinal as u64).to_le_bytes());
    hash.update(&salt.to_le_bytes());
    hash.update(name.as_bytes());
    hash.finalize().as_bytes()[..16].try_into().unwrap()
}

fn overlay_snow_material_id(
    scene: &mut ba_scene_graph::Scene,
    doc: &Document,
    overlay_to_engine_mat: &HashMap<u32, String>,
    engine_materials: &HashMap<String, ba_scene_graph::Id>,
    material_ids: &mut HashMap<usize, ba_scene_graph::Id>,
    index: usize,
) -> Result<ba_scene_graph::Id> {
    if let Some(&id) = material_ids.get(&index) {
        return Ok(id);
    }
    let id = if let Some(name) = overlay_to_engine_mat.get(&(index as u32)) {
        *engine_materials.get(name).ok_or_else(|| {
            (
                BaStatus::Engine,
                format!("snow material '{name}' is missing from the engine snapshot"),
            )
        })?
    } else {
        let graph = doc.textures.graphs.get(&index).ok_or_else(|| {
            (
                BaStatus::Engine,
                format!("missing snow material graph {index}"),
            )
        })?;
        let published = crate::shader::publish(graph, index, &doc.textures, &mut scene.assets)
            .map_err(|error| {
                (
                    BaStatus::Engine,
                    format!("publishing snow material {index}: {error:#}"),
                )
            })?;
        let name = doc
            .scene
            .materials
            .get(index)
            .map(|material| material.name.as_str())
            .unwrap_or("");
        let mut salt = 0u32;
        loop {
            let id = snow_id(b"snow-material", name, index, salt);
            if let Some(existing) = scene.materials.get(&id) {
                if existing == &published {
                    break id;
                }
                salt = salt.checked_add(1).ok_or_else(|| {
                    (
                        BaStatus::Engine,
                        "snow material id collision overflow".to_owned(),
                    )
                })?;
                continue;
            }
            scene.materials.insert(id, published);
            break id;
        }
    };
    material_ids.insert(index, id);
    Ok(id)
}

fn overlay_cling_material_id(
    scene: &mut ba_scene_graph::Scene,
    doc: &Document,
) -> Result<ba_scene_graph::Id> {
    let graph = crate::snow::cling_material_graph()?;
    let published = crate::shader::publish(&graph, 0, &doc.textures, &mut scene.assets)
        .map_err(|error| {
            (
                BaStatus::Engine,
                format!("publishing snow cling material: {error:#}"),
            )
        })?;
    let name = crate::snow::snow_recipe::CLING_MATERIAL;
    let mut salt = 0u32;
    loop {
        let id = snow_id(b"snow-material", name, 0, salt);
        if let Some(existing) = scene.materials.get(&id) {
            if existing == &published {
                return Ok(id);
            }
            salt = salt.checked_add(1).ok_or_else(|| {
                (
                    BaStatus::Engine,
                    "snow cling material id collision overflow".to_owned(),
                )
            })?;
            continue;
        }
        scene.materials.insert(id, published);
        return Ok(id);
    }
}

pub(crate) fn encode_overlay_bapcld02(
    entity: ba_scene_graph::Id,
    material: ba_scene_graph::Id,
    positions: &[[f32; 3]],
    radii: &[f32],
    random: &[f32],
    velocities: &[[f32; 3]],
    attrs: &[(&str, u32, &[f32])],
) -> Option<Vec<u8>> {
    let count = positions.len();
    if count == 0
        || count > i32::MAX as usize
        || radii.len() != count
        || random.len() != count
        || velocities.len() != count
    {
        return None;
    }
    let mut attrs_len = 4usize;
    for (name, components, values) in attrs {
        if !matches!(*components, 1 | 3 | 4) || name.is_empty() {
            return None;
        }
        if values.len() != count.checked_mul(*components as usize)? {
            return None;
        }
        attrs_len = attrs_len
            .checked_add(4)?
            .checked_add(name.len())?
            .checked_add(4)?
            .checked_add(values.len().checked_mul(4)?)?;
    }
    let flags = 2u32 | 4u32;
    let total = 48usize
        .checked_add(count.checked_mul(16)?)?
        .checked_add(count.checked_mul(4)?)?
        .checked_add(count.checked_mul(12)?)?
        .checked_add(attrs_len)?;
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"BAPCLD02");
    out.extend_from_slice(&entity);
    out.extend_from_slice(&material);
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&u32::try_from(count).ok()?.to_le_bytes());
    // The wire format has no negative zero.
    let mut put = |value: f32| out.extend_from_slice(&crate::scene::color_bytes(value));
    for (position, &radius) in positions.iter().zip(radii) {
        position.iter().for_each(|&value| put(value));
        put(radius);
    }
    random.iter().for_each(|&value| put(value));
    velocities.as_flattened().iter().for_each(|&value| put(value));
    out.extend_from_slice(&u32::try_from(attrs.len()).ok()?.to_le_bytes());
    for (name, components, values) in attrs {
        out.extend_from_slice(&u32::try_from(name.len()).ok()?.to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&components.to_le_bytes());
        crate::scene::append_f32_bytes(&mut out, values);
    }
    Some(out)
}

fn stage_overlay_cling(
    scene: &mut ba_scene_graph::Scene,
    counter: &mut usize,
    index: usize,
    material: ba_scene_graph::Id,
    points: &[ba_snow_gpu::ClingPoint],
) -> Result<bool> {
    let mut positions = Vec::with_capacity(points.len());
    let mut radii = Vec::with_capacity(points.len());
    let mut random = Vec::with_capacity(points.len());
    let mut velocities = Vec::with_capacity(points.len());
    let mut pack = Vec::with_capacity(points.len());
    let mut wet = Vec::with_capacity(points.len());
    let mut snow_state = Vec::with_capacity(points.len());
    for point in points {
        if !point.position.iter().all(|value| value.is_finite())
            || !point.velocity.iter().all(|value| value.is_finite())
            || !point.radius.is_finite()
            || point.radius <= 0.0
            || !point.pack.is_finite()
            || !point.wet.is_finite()
            || !point.random.is_finite()
        {
            continue;
        }
        positions.push(point.position);
        radii.push(point.radius);
        random.push(point.random);
        velocities.push(point.velocity);
        pack.push(point.pack);
        wet.push(point.wet);
        snow_state.push([
            (point.pack * 0.15).clamp(0.0, 0.15),
            0.35,
            (point.wet * 0.25).clamp(0.0, 0.04),
            1.0,
        ]);
    }
    if positions.is_empty() {
        return Ok(false);
    }
    let slot_index = loop {
        let slot = *counter;
        *counter = (*counter).checked_add(1).ok_or_else(|| {
            (
                BaStatus::Engine,
                "snow mesh id counter overflow".to_owned(),
            )
        })?;
        if !scene.entities.contains_key(&crate::scene::id(3, slot))
            && !scene.meshes.contains_key(&crate::scene::id(4, slot))
        {
            break slot;
        }
    };
    let entity_id = crate::scene::id(3, slot_index);
    let name = format!("Snow.{index}.Cling");
    let name_id = scene
        .resources
        .string(&name)
        .map_err(|error| (BaStatus::Engine, error.to_string()))?;
    let mut entity = ba_scene_graph::Entity::new(entity_id);
    entity.name = name_id;
    entity.visibility &= !32;
    scene.entities.insert(entity_id, entity);
    let attr_values = [
        ("snow_pack", 1u32, pack.as_slice()),
        ("snow_wet", 1u32, wet.as_slice()),
        ("snow_state", 4u32, snow_state.as_flattened()),
    ];
    let bytes = encode_overlay_bapcld02(
        entity_id,
        material,
        &positions,
        &radii,
        &random,
        &velocities,
        &attr_values,
    )
    .ok_or_else(|| {
        (
            BaStatus::Engine,
            format!("snow cling '{name}' could not be encoded"),
        )
    })?;
    let hash = ba_scene_graph::wire::slab_hash(13, 1, 1, bytes.len() as u64, &bytes);
    let id: ba_scene_graph::Id = hash[..16].try_into().expect("16-byte hash");
    scene.assets.0.entry(id).or_insert(bytes);
    Ok(true)
}

fn stage_overlay_powder(
    scene: &mut ba_scene_graph::Scene,
    counter: &mut usize,
    index: usize,
    material: ba_scene_graph::Id,
    points: &[ba_snow_gpu::AirborneSnow],
) -> Result<bool> {
    let mut positions = Vec::with_capacity(points.len());
    let mut radii = Vec::with_capacity(points.len());
    let mut random = Vec::with_capacity(points.len());
    let mut velocities = Vec::with_capacity(points.len());
    let mut mass = Vec::with_capacity(points.len());
    let mut age = Vec::with_capacity(points.len());
    let mut flake_shade = Vec::with_capacity(points.len());
    for record in points {
        if !record.position.iter().all(|value| value.is_finite())
            || !record.velocity.iter().all(|value| value.is_finite())
            || !record.radius.is_finite()
            || record.radius <= 0.0
            || !record.mass.is_finite()
            || !record.age.is_finite()
        {
            continue;
        }
        let kind = record.kind as usize;
        if kind != ba_snow_gpu::AirKind::Powder as usize {
            continue;
        }
        let hash = crate::sim_persist::snow_flake_hash(record.id, record.seed);
        let flake_random = ((hash >> 8) & 0x00FF_FFFF) as f32 / 16_777_216.0;
        let fade = 1.0 / (1.0 + record.age.max(0.0) * 0.12);
        positions.push(record.position);
        radii.push(record.radius);
        random.push(flake_random);
        velocities.push(record.velocity);
        mass.push(record.mass);
        age.push(record.age);
        flake_shade.push([
            kind as f32 / 4.0,
            flake_random,
            fade,
            crate::sim_persist::POWDER_THINNESS,
        ]);
    }
    if positions.is_empty() {
        return Ok(false);
    }
    let slot_index = loop {
        let slot = *counter;
        *counter = (*counter).checked_add(1).ok_or_else(|| {
            (
                BaStatus::Engine,
                "snow mesh id counter overflow".to_owned(),
            )
        })?;
        if !scene.entities.contains_key(&crate::scene::id(3, slot))
            && !scene.meshes.contains_key(&crate::scene::id(4, slot))
            && !scene.entities.contains_key(&crate::scene::id(6, slot))
        {
            break slot;
        }
    };
    let entity_id = crate::scene::id(6, slot_index);
    let name = format!("Snow.{index}.Powder");
    let name_id = scene
        .resources
        .string(&name)
        .map_err(|error| (BaStatus::Engine, error.to_string()))?;
    let mut entity = ba_scene_graph::Entity::new(entity_id);
    entity.name = name_id;
    entity.visibility &= !32;
    scene.entities.insert(entity_id, entity);
    let attr_values = [
        ("mass", 1u32, mass.as_slice()),
        ("age", 1u32, age.as_slice()),
        ("flake_shade", 4u32, flake_shade.as_flattened()),
    ];
    let bytes = encode_overlay_bapcld02(
        entity_id,
        material,
        &positions,
        &radii,
        &random,
        &velocities,
        &attr_values,
    )
    .ok_or_else(|| {
        (
            BaStatus::Engine,
            format!("snow powder '{name}' could not be encoded"),
        )
    })?;
    let hash = ba_scene_graph::wire::slab_hash(13, 1, 1, bytes.len() as u64, &bytes);
    let id: ba_scene_graph::Id = hash[..16].try_into().expect("16-byte hash");
    scene.assets.0.entry(id).or_insert(bytes);
    Ok(true)
}

fn append_overlay_snow(
    scene: &mut ba_scene_graph::Scene,
    doc: &Document,
    overlay_to_engine_mat: &HashMap<u32, String>,
    engine_materials: &HashMap<String, ba_scene_graph::Id>,
    frame: u32,
) -> Result<bool> {
    if doc.film.snow.is_empty() {
        return Ok(false);
    }
    if !doc.film.liquids.is_empty() {
        crate::coupling::prepare_coupled_frame(doc, frame)
            .map_err(|error| (BaStatus::Engine, format!("{error:#}")))?;
    }
    let camera_id = scene.render.camera;
    let camera = scene
        .entities
        .get(&camera_id)
        .map(|entity| {
            let t = entity.transform;
            [t[3], t[7], t[11]]
        })
        .unwrap_or([0.0; 3]);
    let lens = scene
        .cameras
        .get(&camera_id)
        .map(|camera| camera.lens_mm)
        .unwrap_or(50.0);
    let sources = doc.film.snow.clone();
    let sample = crate::snow::sample_overlay_snow(&sources, frame, camera, lens)
        .map_err(|error| (BaStatus::Engine, format!("{error:#}")))?;
    let crate::snow::OverlaySnowSample {
        scene: snow_scene,
        normals,
        rain,
        velocity,
        snow_mist,
        solid_feedback,
        cling,
        powder,
    } = sample;
    for (id, bytes) in &doc.textures.assets.0 {
        scene
            .assets
            .0
            .entry(*id)
            .or_insert_with(|| bytes.clone());
    }
    for bytes in doc.textures.arrays.values() {
        scene
            .resources
            .raw(8, bytes.clone())
            .map_err(|error| (BaStatus::Engine, error.to_string()))?;
    }
    let mut material_ids: HashMap<usize, ba_scene_graph::Id> = HashMap::new();
    for object in &snow_scene.meshes {
        let face_count = object.geometry.face_offsets.len().saturating_sub(1);
        if object.geometry.material_indices.len() != face_count && face_count > 0 {
            return Err((
                BaStatus::Engine,
                format!(
                    "snow mesh '{}' material index count does not match face count",
                    object.name
                ),
            ));
        }
        for &raw in &object.geometry.material_indices {
            if raw < 0 {
                return Err((
                    BaStatus::Engine,
                    format!("snow mesh '{}' has a negative material index", object.name),
                ));
            }
            let _ = overlay_snow_material_id(
                scene,
                doc,
                overlay_to_engine_mat,
                engine_materials,
                &mut material_ids,
                raw as usize,
            )?;
        }
    }
    for entry in &powder {
        let _ = overlay_snow_material_id(
            scene,
            doc,
            overlay_to_engine_mat,
            engine_materials,
            &mut material_ids,
            entry.material as usize,
        )?;
    }
    let cling_material_id = if cling.is_empty() {
        None
    } else {
        Some(overlay_cling_material_id(scene, doc)?)
    };
    let mut counter = 0usize;
    let mut added = false;
    let mut motion_entries = Vec::new();
    for (index, object) in snow_scene.meshes.iter().enumerate() {
        let slot_index = loop {
            let slot = counter;
            counter = counter.checked_add(1).ok_or_else(|| {
                (
                    BaStatus::Engine,
                    "snow mesh id counter overflow".to_owned(),
                )
            })?;
            if !scene.entities.contains_key(&crate::scene::id(3, slot))
                && !scene.meshes.contains_key(&crate::scene::id(4, slot))
            {
                break slot;
            }
        };
        let entity_id = crate::scene::id(3, slot_index);
        let mesh_id = crate::scene::id(4, slot_index);
        let face_count = object.geometry.face_offsets.len().saturating_sub(1);
        let mut unique: Vec<usize> = Vec::new();
        let mut slot_of: HashMap<usize, usize> = HashMap::new();
        let mut remapped = Vec::with_capacity(face_count);
        for &raw in object.geometry.material_indices.iter().take(face_count) {
            if raw < 0 {
                return Err((
                    BaStatus::Engine,
                    format!("snow mesh '{}' has a negative material index", object.name),
                ));
            }
            let doc_index = raw as usize;
            let slot = if let Some(&slot) = slot_of.get(&doc_index) {
                slot
            } else {
                let slot = unique.len();
                slot_of.insert(doc_index, slot);
                unique.push(doc_index);
                slot
            };
            remapped.push(i32::try_from(slot).map_err(|_| {
                (
                    BaStatus::Engine,
                    format!("too many snow material slots on '{}'", object.name),
                )
            })?);
        }
        let slots = unique
            .iter()
            .map(|index| {
                material_ids.get(index).copied().ok_or_else(|| {
                    (
                        BaStatus::Engine,
                        format!("snow mesh '{}' references an unknown material", object.name),
                    )
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut geometry = object.geometry.clone();
        geometry.material_indices = remapped;
        let what = format!("mesh '{}'", object.name);
        let mut mesh = crate::scene::export_geometry(&geometry, &slots, &what)
            .map_err(|error| (BaStatus::Engine, format!("{error:#}")))?;
        if let Some((_, values)) = normals.iter().find(|(i, _)| *i == index) {
            if values.len() != mesh.positions.len() {
                return Err((
                    BaStatus::Engine,
                    format!("snow mesh '{}' normal count mismatch", object.name),
                ));
            }
            if values.iter().flatten().any(|value| !value.is_finite()) {
                return Err((
                    BaStatus::Engine,
                    format!("snow mesh '{}' has non-finite normals", object.name),
                ));
            }
            mesh.normals = values.clone();
            mesh.tri_flags.fill(1);
        }
        let hashes = crate::scene::compute_mesh_hashes(&mesh);
        let mut is_rain_film = false;
        for (attr_index, label, values) in &rain {
            if *attr_index != index {
                continue;
            }
            if values.len() != mesh.positions.len() {
                return Err((
                    BaStatus::Engine,
                    format!("snow mesh '{}' attribute length mismatch", object.name),
                ));
            }
            if values.iter().flatten().any(|value| !value.is_finite()) {
                return Err((
                    BaStatus::Engine,
                    format!("snow mesh '{}' has a non-finite attribute", object.name),
                ));
            }
            crate::scene::mesh_attribute_hashed(
                &mut scene.assets,
                &mesh,
                slot_index,
                Some(&hashes),
                4 + label.len() + 1 + values.len() * 16,
                |data| {
                    data.extend((label.len() as u32).to_le_bytes());
                    data.extend(label.as_bytes());
                    data.push(0);
                    crate::scene::append_f32_array_bytes(data, values);
                },
            )
            .map_err(|error| (BaStatus::Engine, format!("{error:#}")))?;
            if matches!(*label, ".cycles.attr.rain_weight" | ".cycles.attr.wet_mask") {
                is_rain_film = true;
            }
        }
        let name = scene
            .resources
            .string(&object.name)
            .map_err(|error| (BaStatus::Engine, error.to_string()))?;
        scene.meshes.insert(mesh_id, mesh);
        let mut entity = ba_scene_graph::Entity::new(entity_id);
        entity.geometry = mesh_id;
        entity.name = name;
        if is_rain_film {
            entity.visibility &= !32;
        }
        scene.entities.insert(entity_id, entity);
        if let Some((fps, velocity)) = velocity.get(&index) {
            motion_entries.push((mesh_id, *fps, velocity.clone()));
        }
        added = true;
    }
    if let Some(material_id) = cling_material_id {
        for entry in &cling {
            let _ = entry.material;
            if stage_overlay_cling(
                scene,
                &mut counter,
                entry.index,
                material_id,
                &entry.points,
            )? {
                added = true;
            }
        }
    }
    for entry in &powder {
        let material_id = *material_ids.get(&(entry.material as usize)).ok_or_else(|| {
            (
                BaStatus::Engine,
                format!("missing snow powder material {}", entry.material),
            )
        })?;
        if stage_overlay_powder(
            scene,
            &mut counter,
            entry.index,
            material_id,
            &entry.points,
        )? {
            added = true;
        }
    }
    crate::snow::apply_overlay_motion(scene, &motion_entries)
        .map_err(|error| (BaStatus::Engine, format!("{error:#}")))?;
    if !solid_feedback.is_empty() {
        for item in &solid_feedback {
            if item.contacts.is_empty() {
                continue;
            }
            // Names are interned, so equal names share one id.
            let name = scene
                .resources
                .string(&item.part.object_name)
                .map_err(|error| (BaStatus::Engine, error.to_string()))?;
            let matched: Vec<_> = scene
                .entities
                .iter()
                .filter(|(_, entity)| entity.name == name)
                .map(|(&eid, entity)| (eid, entity.geometry))
                .collect();
            for (eid, gid) in matched {
                let Some(mesh) = scene.meshes.get(&gid) else {
                    continue;
                };
                if mesh.positions.len() != item.contacts.len() {
                    continue;
                }
                let hashes = crate::scene::compute_mesh_hashes(mesh);
                let attributes = item.attributes();
                // `s.snow_apply_contact` leaves its own frame's snow on the
                // mesh. The renderer takes whichever copy it meets first, so
                // the stored one has to go before this frame's goes in.
                crate::scene::drop_entity_attributes(
                    &mut scene.assets,
                    eid,
                    &attributes.each_ref().map(|(label, _)| *label),
                );
                for (label, values) in &attributes {
                    crate::scene::mesh_attribute_for_entity(
                        &mut scene.assets,
                        mesh,
                        eid,
                        Some(&hashes),
                        4 + label.len() + 1 + values.len() * 16,
                        |data| {
                            data.extend((label.len() as u32).to_le_bytes());
                            data.extend(label.as_bytes());
                            data.push(0);
                            crate::scene::append_f32_array_bytes(data, values);
                        },
                    )
                    .map_err(|error| (BaStatus::Engine, format!("{error:#}")))?;
                }
                let slot_ids = mesh.slots.clone();
                for mat_id in slot_ids {
                    let mat_name = engine_materials
                        .iter()
                        .find_map(|(name, &id)| (id == mat_id).then_some(name.as_str()))
                        .unwrap_or("");
                    if crate::snow::is_builtin_snow_material(mat_name) {
                        continue;
                    }
                    if let Some(graph) = scene.materials.get_mut(&mat_id) {
                        crate::snow::splice_snow_contact_shader(graph, mat_name)
                            .map_err(|msg| (BaStatus::Engine, msg))?;
                        crate::snow::rewrite_snow_contact_attr_labels(graph);
                    }
                }
                added = true;
            }
        }
    }
    let mist_base = doc.film.smoke.len();
    for mist in &snow_mist {
        crate::snow::emit_mist(scene, mist_base + mist.index, mist)
            .map_err(|error| (BaStatus::Engine, format!("{error:#}")))?;
        added = true;
    }
    Ok(added)
}

pub(crate) fn merge_overlay_snapshot(
    overlay: &mut EngineOverlay,
    snapshot: Arc<Snapshot>,
    frame: u32,
    engine_materials: &HashMap<String, ba_scene_graph::Id>,
    exposed: crate::garment::Exposed,
) -> Result<Arc<Snapshot>> {
    let has_liquids = overlay.has_liquids();
    let has_snow = overlay.has_snow();
    let overlay_to_engine_mat = overlay.overlay_to_engine_mat.clone();
    let materialized_objects = overlay.materialized_objects.clone();
    let materialized_materials = overlay.materialized_mesh_materials.clone();
    let materialized_mat_indices = overlay.materialized_mat_indices.clone();
    let has_effects = overlay.doc.as_ref().is_some_and(|doc| {
        doc.film.atmosphere.is_some()
            || doc.film.color_config.is_some()
            || !doc.film.smoke.is_empty()
            || (has_liquids && !materialized_objects.is_empty())
            || has_snow
    });
    if !has_effects && exposed.is_empty() {
        return Ok(snapshot);
    }
    let mut scene = ba_core::scene::rebuild(&snapshot)
        .map_err(|error| (BaStatus::Engine, format!("{error:#}")))?;
    let mut changed = !exposed.is_empty();
    crate::garment::blur(&mut scene, exposed)
        .map_err(|error| (BaStatus::Engine, format!("{error:#}")))?;
    let doc = overlay.ensure_doc();
    if let Some(params) = doc.film.atmosphere {
        crate::scene::atmosphere(&mut scene, params).map_err(engine)?;
        changed = true;
    }
    if let Some(color) = &doc.film.color_config {
        let view = scene
            .resources
            .string(&color.view_transform)
            .map_err(|error| (BaStatus::Engine, error.to_string()))?;
        let look = if color.look.is_empty() || color.look == "None" {
            ba_scene_graph::NULL
        } else {
            scene
                .resources
                .string(&color.look)
                .map_err(|error| (BaStatus::Engine, error.to_string()))?
        };
        scene.color.view = view;
        scene.color.look = look;
        scene.color.exposure = color.exposure;
        scene.color.gamma = color.gamma;
        changed = true;
    }
    for (index, source) in doc.film.smoke.iter().enumerate() {
        let mut guard = source
            .lock()
            .map_err(|_| (BaStatus::Engine, "smoke source poisoned".to_owned()))?;
        guard
            .append(&mut scene, index, frame)
            .map_err(|error| (BaStatus::Engine, format!("{error:#}")))?;
        changed = true;
    }
    if has_snow
        && append_overlay_snow(
            &mut scene,
            doc,
            &overlay_to_engine_mat,
            engine_materials,
            frame,
        )?
    {
        changed = true;
    }
    if has_liquids && !materialized_objects.is_empty() {
        for (id, bytes) in &doc.textures.assets.0 {
            scene
                .assets
                .0
                .entry(*id)
                .or_insert_with(|| bytes.clone());
        }
        for bytes in doc.textures.arrays.values() {
            scene
                .resources
                .raw(8, bytes.clone())
                .map_err(|error| (BaStatus::Engine, error.to_string()))?;
        }
        let object_names: HashSet<String> = materialized_objects.into_iter().collect();
        let mut targets: Vec<(String, ba_scene_graph::Id, ba_scene_graph::Id)> = Vec::new();
        for (&entity_id, entity) in &scene.entities {
            if entity.name == ba_scene_graph::NULL {
                continue;
            }
            let bytes = scene
                .resources
                .bytes(entity.name)
                .ok_or_else(|| (BaStatus::Engine, "missing entity name slab".to_owned()))?;
            let name = decode_string_slab(bytes)?;
            if object_names.contains(&name) {
                targets.push((name, entity_id, entity.geometry));
            }
        }
        for (name, entity_id, geometry) in targets {
            let slot_names = materialized_materials.get(&name).ok_or_else(|| {
                (
                    BaStatus::Engine,
                    format!("missing material slot mapping for {name}"),
                )
            })?;
            let slots: Vec<ba_scene_graph::Id> = if geometry == [0; 16] {
                let Some(bytes) = scene.assets.0.values().find(|bytes| {
                    bytes.len() >= 40
                        && bytes.starts_with(b"BAPCLD02")
                        && bytes.get(8..24) == Some(&entity_id[..])
                }) else {
                    continue;
                };
                let mat_id: ba_scene_graph::Id = bytes[24..40].try_into().unwrap();
                vec![mat_id]
            } else {
                let mesh = scene.meshes.get(&geometry).ok_or_else(|| {
                    (
                        BaStatus::Engine,
                        format!("missing mesh record for {name}"),
                    )
                })?;
                if mesh.slots.len() != slot_names.len() {
                    return Err((
                        BaStatus::Engine,
                        format!(
                            "material slot count mismatch for {name}: snapshot {} vs overlay {}",
                            mesh.slots.len(),
                            slot_names.len()
                        ),
                    ));
                }
                mesh.slots.clone()
            };
            if slots.len() != slot_names.len() {
                return Err((
                    BaStatus::Engine,
                    format!(
                        "material slot count mismatch for {name}: snapshot {} vs overlay {}",
                        slots.len(),
                        slot_names.len()
                    ),
                ));
            }
            for (slot, slot_name) in slots.iter().zip(slot_names.iter()) {
                let Some(&index) = materialized_mat_indices.get(slot_name) else {
                    continue;
                };
                let graph = doc.textures.graphs.get(&index).ok_or_else(|| {
                    (
                        BaStatus::Engine,
                        format!("missing overlay material graph {index}"),
                    )
                })?;
                let published =
                    crate::shader::publish(graph, index, &doc.textures, &mut scene.assets)
                        .map_err(|error| {
                            (BaStatus::Engine, format!("publishing material: {error:#}"))
                        })?;
                scene.materials.insert(*slot, published);
                changed = true;
            }
        }
    }
    if !changed {
        return Ok(snapshot);
    }
    scene.frame = i32::try_from(frame).unwrap_or(i32::MAX);
    let built = scene
        .build()
        .map_err(|error| (BaStatus::Engine, error.to_string()))?;
    Ok(Arc::new(built))
}

pub fn engine_qa_summary(engine: &NativeEngine) -> serde_json::Value {
    engine_qa_summary_with_overlay(engine, None)
}

pub fn engine_qa_summary_with_overlay(
    engine: &NativeEngine,
    overlay: Option<&EngineOverlay>,
) -> serde_json::Value {
    let blend = engine.document();
    let mut object_count = 0u64;
    let mut mesh_count = 0u64;
    let mut light_count = 0u64;
    let mut camera_count = 0u64;
    let mut total_vertices = 0u64;
    let mut total_faces = 0u64;
    let mut total_loops = 0u64;
    for object in blend.ids("OB") {
        object_count += 1;
        match object.int("type") {
            1 => {
                mesh_count += 1;
                if let Some(mesh) = object.follow("data").filter(|mesh| mesh.ty() == "Mesh") {
                    let vertices = mesh.int("totvert").max(mesh.int("verts_num")).max(0) as u64;
                    let faces = mesh.int("totpoly").max(mesh.int("faces_num")).max(0) as u64;
                    let loops = mesh.int("totloop").max(mesh.int("corners_num")).max(0) as u64;
                    total_vertices += vertices;
                    total_faces += faces;
                    total_loops += loops;
                }
            }
            10 => light_count += 1,
            11 => camera_count += 1,
            _ => {}
        }
    }
    let triangles = total_loops.saturating_sub(total_faces.saturating_mul(2));
    let shots = engine
        .active_scene()
        .ok()
        .and_then(|scene| engine.collection_items(scene, "timeline_markers").ok())
        .map_or(0u64, |markers| markers.len() as u64);
    let fluid_sources = overlay.map_or(0, |overlay| overlay.fluid_source_count() as u64);
    let snow_sources = overlay.map_or(0, |overlay| overlay.snow_source_count() as u64);
    let garment_sources = overlay.map_or(0, |overlay| overlay.garment_source_count() as u64);
    let smoke_sources = overlay.map_or(0, |overlay| overlay.smoke_source_count() as u64);
    let assets = overlay
        .and_then(|overlay| overlay.doc.as_ref())
        .map_or(0u64, |doc| doc.film.assets.len() as u64);
    serde_json::json!({
        "frame": engine.frame(),
        "objects": object_count,
        "meshes": mesh_count,
        "vertices": total_vertices,
        "faces": total_faces,
        "triangles": triangles,
        "materials": blend.ids("MA").count(),
        "lights": light_count,
        "cameras": camera_count,
        "collections": blend.ids("GR").count(),
        "shots": shots,
        "fluid_sources": fluid_sources,
        "snow_sources": snow_sources,
        "garment_sources": garment_sources,
        "smoke_sources": smoke_sources,
        "assets": assets,
        "bounds": serde_json::Value::Null,
    })
}

pub fn engine_materialize_overlay(
    engine: &mut NativeEngine,
    overlay: &mut EngineOverlay,
    frame: u32,
) -> std::result::Result<bool, String> {
    materialize_overlay_to_engine(engine, overlay, frame).map_err(|(_, message)| message)
}

/// Materializes the overlay and classifies failures as invalid state or internal errors.
pub fn engine_materialize_overlay_classified(
    engine: &mut NativeEngine,
    overlay: &mut EngineOverlay,
    frame: u32,
) -> std::result::Result<bool, (OverlayErrorKind, String)> {
    let mut err_kind = None;
    materialize_overlay_to_engine_inner(engine, overlay, frame, &mut err_kind).map_err(
        |(status, message)| {
            let kind = err_kind.unwrap_or(match status {
                BaStatus::InvalidArgument | BaStatus::Io => OverlayErrorKind::InvalidState,
                _ => OverlayErrorKind::Internal,
            });
            (kind, message)
        },
    )
}

/// Puts the garments and cloths of `overlay` in place at `frame`. The caller restores the document from
/// a checkpoint. Returns whether there are any.
pub fn engine_dress_garments(
    engine: &mut NativeEngine,
    overlay: &EngineOverlay,
    frame: u32,
) -> std::result::Result<bool, String> {
    let dressing = overlay.dressing();
    crate::garment::dress(engine, &dressing, frame).map_err(|(_, message)| message)?;
    Ok(!dressing.is_empty())
}
