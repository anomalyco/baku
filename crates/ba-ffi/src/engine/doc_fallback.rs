//! Standalone C ABI entry points for the direct engine APIs.
//!
//! Engine-backed scenes dispatch into `EngineCtx`; standalone document
//! scenes implement the same operations over the writer/timeline document.

use super::*;
use crate::{
    BaCamera, BaCameraEx, BaStatus, Document, Failure, Result, SCENES, film, invalid,
    model, path_text, pointer, scene, slice, text, with,
};
use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};
use std::{collections::HashSet, ffi::c_char};

const KIND_MESH: u32 = 1;
const KIND_LIGHT: u32 = 3;
const KIND_CAMERA: u32 = 4;

const ALIGN_CENTER: u32 = 0;
const ALIGN_MIN: u32 = 1;
const ALIGN_MAX: u32 = 2;
const ALIGN_MIN_TO_MAX: u32 = 3;
const ALIGN_MAX_TO_MIN: u32 = 4;

const MAT_METALLIC: u32 = 0;
const MAT_ROUGHNESS: u32 = 1;
const MAT_IOR: u32 = 2;
const MAT_ALPHA: u32 = 3;
const MAT_SUBSURFACE: u32 = 4;
const MAT_SUBSURFACE_SCALE: u32 = 5;
const MAT_SPECULAR: u32 = 6;
const MAT_ANISOTROPIC: u32 = 7;
const MAT_TRANSMISSION: u32 = 8;
const MAT_COAT: u32 = 9;
const MAT_COAT_ROUGHNESS: u32 = 10;
const MAT_COAT_IOR: u32 = 11;
const MAT_SHEEN: u32 = 12;
const MAT_SHEEN_ROUGHNESS: u32 = 13;
const MAT_EMISSION_STRENGTH: u32 = 14;
const MAT_THIN_FILM_THICKNESS: u32 = 15;
const MAT_THIN_FILM_IOR: u32 = 16;
const MAT_DIFFUSE_ROUGHNESS: u32 = 17;

const MAT_BASE_COLOR: u32 = 100;
const MAT_EMISSION_COLOR: u32 = 101;
const MAT_SPECULAR_TINT: u32 = 102;
const MAT_COAT_TINT: u32 = 103;
const MAT_SHEEN_TINT: u32 = 104;
const MAT_SUBSURFACE_RADIUS: u32 = 105;

const FALLBACK_LIGHT_OBJ_TAG: u32 = 0x4000_0000;
const FALLBACK_CAMERA_OBJ_TAG: u32 = 0x8000_0000;

const META_ENTITY: &str = "ba_direct_meta";
const SLOT_SELECTION: &str = "selection";
const SLOT_FRAME_RANGE: &str = "frame_range";
const SLOT_FPS: &str = "fps";
const SLOT_CAMERAS: &str = "cameras";
const SLOT_LIGHT_NAMES: &str = "light_names";
const SLOT_DELETED: &str = "deleted_objects";
const SLOT_HIDDEN: &str = "hidden_objects";

fn eng_fail(e: impl std::fmt::Display) -> Failure {
    (BaStatus::Engine, format!("{e:#}"))
}

fn nonnegative(vals: impl IntoIterator<Item = f32>) -> bool {
    vals.into_iter().all(|v| v.is_finite() && v >= 0.0)
}

fn out_u32(items: &[u32], out: *mut u32, cap: usize, out_len: *mut usize) -> Result {
    unsafe { super::write_u32_buf(items, out, cap, out_len) }
}

fn out_bytes(data: &[u8], out: *mut u8, cap: usize, out_len: *mut usize) -> Result {
    unsafe { super::write_bytes_buf(data, out, cap, out_len) }
}

fn out_names(items: &[String], out: *mut u8, cap: usize, out_len: *mut usize) -> Result {
    unsafe { super::write_nul_list_buf(items, out, cap, out_len) }
}

fn write_vec3(out: *mut f32, v: [f32; 3]) -> Result {
    super::check_finite3(v, "vector")?;
    let out = pointer(out.cast::<[f32; 3]>())?;
    unsafe { out.write(v) };
    Ok(())
}

fn write_mat4_f32(out: *mut f32, v: [f32; 4]) -> Result {
    super::check_finite3([v[0], v[1], v[2]], "color")?;
    super::check_finite(v[3], "color alpha")?;
    let out = pointer(out.cast::<[f32; 4]>())?;
    unsafe { out.write(v) };
    Ok(())
}

// ---------------------------------------------------------------------------
// Fallback document metadata helpers
// ---------------------------------------------------------------------------

#[derive(Clone, Serialize, Deserialize, Default)]
struct FallbackSelection {
    ids: Vec<u32>,
}

#[derive(Clone, Serialize, Deserialize)]
struct FallbackFps {
    fps: u32,
    fps_base: f32,
}

impl Default for FallbackFps {
    fn default() -> Self {
        Self {
            fps: 24,
            fps_base: 1.0,
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
struct FallbackCamera {
    name: String,
    location: [f32; 3],
    rotation: [f32; 3],
    scale: [f32; 3],
    lens_mm: f32,
    focus_m: f32,
    fstop: f32,
    shift_x: f32,
    shift_y: f32,
}

impl FallbackCamera {
    fn transform(&self) -> ba_data_abi::blend::writer::Transform {
        ba_data_abi::blend::writer::Transform {
            location: self.location,
            rotation: self.rotation,
            scale: self.scale,
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
struct FallbackCameras {
    active: u32,
    list: Vec<FallbackCamera>,
}

impl Default for FallbackCameras {
    fn default() -> Self {
        Self {
            active: u32::MAX,
            list: Vec::new(),
        }
    }
}

fn meta_read<T: serde::de::DeserializeOwned>(doc: &Document, slot: &str) -> Result<Option<T>> {
    let Some(bytes) = doc
        .ext_states
        .get(&(META_ENTITY.to_owned(), slot.to_owned()))
    else {
        return Ok(None);
    };
    serde_json::from_slice(bytes)
        .map(Some)
        .map_err(|e| invalid(&format!("corrupt scene metadata {slot}: {e}")))
}

fn meta_write<T: Serialize>(doc: &mut Document, slot: &str, value: &T) -> Result {
    let bytes = serde_json::to_vec(value)
        .map_err(|e| invalid(&format!("cannot encode scene metadata {slot}: {e}")))?;
    doc.ext_states
        .insert((META_ENTITY.to_owned(), slot.to_owned()), bytes);
    Ok(())
}

fn meta_slot<'a>(doc: &'a Document, slot: &str) -> Option<&'a Vec<u8>> {
    doc.ext_states
        .get(&(META_ENTITY.to_owned(), slot.to_owned()))
}

fn set_meta_bytes(doc: &mut Document, slot: String, bytes: Vec<u8>) {
    doc.ext_states.insert((META_ENTITY.to_owned(), slot), bytes);
}

fn fallback_deleted(doc: &Document) -> Result<HashSet<u32>> {
    Ok(meta_read::<Vec<u32>>(doc, SLOT_DELETED)?
        .unwrap_or_default()
        .into_iter()
        .collect())
}

fn fallback_mark_deleted(doc: &mut Document, id: u32) -> Result {
    let mut ids: Vec<u32> = meta_read::<Vec<u32>>(doc, SLOT_DELETED)?.unwrap_or_default();
    if !ids.contains(&id) {
        ids.push(id);
    }
    meta_write(doc, SLOT_DELETED, &ids)
}

fn fallback_hidden_set(doc: &Document) -> Result<HashSet<u32>> {
    Ok(meta_read::<Vec<u32>>(doc, SLOT_HIDDEN)?
        .unwrap_or_default()
        .into_iter()
        .collect())
}

fn fallback_set_hidden_tag(doc: &mut Document, id: u32, hidden: bool) -> Result {
    let mut ids: Vec<u32> = meta_read::<Vec<u32>>(doc, SLOT_HIDDEN)?.unwrap_or_default();
    if hidden {
        if !ids.contains(&id) {
            ids.push(id);
        }
    } else {
        ids.retain(|&v| v != id);
    }
    meta_write(doc, SLOT_HIDDEN, &ids)
}

fn fallback_frame_range(doc: &Document) -> Result<(i32, i32)> {
    Ok(meta_read::<[i32; 2]>(doc, SLOT_FRAME_RANGE)?
        .unwrap_or([1, 250])
        .into())
}

fn fallback_fps(doc: &Document) -> Result<FallbackFps> {
    Ok(meta_read::<FallbackFps>(doc, SLOT_FPS)?.unwrap_or_default())
}

fn fallback_selection(doc: &Document) -> Result<Vec<u32>> {
    Ok(meta_read::<FallbackSelection>(doc, SLOT_SELECTION)?
        .unwrap_or_default()
        .ids)
}

fn fallback_store_selection(doc: &mut Document, ids: Vec<u32>) -> Result {
    meta_write(doc, SLOT_SELECTION, &FallbackSelection { ids })
}

fn fallback_loaded_cameras(doc: &Document) -> Result<FallbackCameras> {
    if let Some(cams) = meta_read::<FallbackCameras>(doc, SLOT_CAMERAS)? {
        return Ok(cams);
    }
    let mut cams = FallbackCameras::default();
    if doc.source.is_some() {
        cams.list.push(FallbackCamera {
            name: "Camera".to_owned(),
            location: doc.scene.camera.location,
            rotation: doc.scene.camera.rotation,
            scale: doc.scene.camera.scale,
            lens_mm: doc.scene.lens,
            focus_m: 0.0,
            fstop: 0.0,
            shift_x: 0.0,
            shift_y: 0.0,
        });
        cams.active = 0;
    }
    Ok(cams)
}

fn fallback_store_cameras(doc: &mut Document, cams: &FallbackCameras) -> Result {
    meta_write(doc, SLOT_CAMERAS, cams)
}

fn fallback_sync_active_camera(doc: &mut Document, cams: &FallbackCameras) -> Result {
    let Some(cam) = cams.list.get(cams.active as usize) else {
        return Ok(());
    };
    super::check_finite3(cam.location, "camera location")?;
    super::check_finite3(cam.rotation, "camera rotation")?;
    super::check_finite3(cam.scale, "camera scale")?;
    super::check_finite(cam.lens_mm, "camera lens")?;
    if cam.lens_mm <= 0.0 {
        return Err(invalid("camera lens must be positive"));
    }
    doc.scene.camera = cam.transform();
    doc.scene.lens = cam.lens_mm;
    if cam.focus_m > 0.0 && cam.fstop > 0.0 {
        let frame = doc.film.frame;
        doc.film
            .camera_tracks
            .dof
            .insert(frame, [cam.focus_m, cam.fstop]);
    } else {
        doc.film.camera_tracks.dof.clear();
    }
    let mut ex = doc.film.camera_ex.unwrap_or(BaCameraEx {
        projection: 0,
        sensor_fit: 0,
        sensor_x_mm: 0.0,
        sensor_y_mm: 0.0,
        shift_x: 0.0,
        shift_y: 0.0,
        ortho_scale: 0.0,
        near: 0.0,
        far: 0.0,
        blades: 0,
        blade_rotation: 0.0,
        aperture_ratio: 0.0,
    });
    ex.shift_x = cam.shift_x;
    ex.shift_y = cam.shift_y;
    doc.film.camera_ex = Some(ex);
    Ok(())
}

fn unique_name_in_list(base: &str, existing: &[String]) -> String {
    if !existing.iter().any(|name| name == base) {
        return base.to_owned();
    }
    let stem = base
        .rsplit_once('.')
        .filter(|(_, tail)| !tail.is_empty() && tail.bytes().all(|c| c.is_ascii_digit()))
        .map_or(base, |(head, _)| head);
    let mut index = 1u32;
    loop {
        let candidate = format!("{stem}.{index:03}");
        if !existing.iter().any(|name| name == &candidate) {
            return candidate;
        }
        index = index
            .checked_add(1)
            .expect("shape name suffix space exhausted");
    }
}

fn default_light_name(id: u32) -> String {
    if id == 0 {
        "Light".to_owned()
    } else {
        format!("Light.{id:03}")
    }
}

fn fallback_light_names(doc: &Document) -> Result<Vec<String>> {
    let count = doc.film.lights.len();
    let mut names: Vec<String> =
        meta_read::<Vec<String>>(doc, SLOT_LIGHT_NAMES)?.unwrap_or_default();
    while names.len() < count {
        names.push(default_light_name(names.len() as u32));
    }
    names.truncate(count);
    Ok(names)
}

fn fallback_store_light_names(doc: &mut Document, names: &[String]) -> Result {
    meta_write(doc, SLOT_LIGHT_NAMES, &names.to_vec())
}

fn fallback_light_name(doc: &Document, id: u32) -> Result<String> {
    let names = fallback_light_names(doc)?;
    names
        .get(id as usize)
        .cloned()
        .ok_or_else(|| invalid("light id out of range"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FbObject {
    Mesh(u32),
    Light(u32),
    Camera(u32),
}

fn encode_light_object(id: u32) -> u32 {
    FALLBACK_LIGHT_OBJ_TAG | id
}

fn encode_camera_object(id: u32) -> u32 {
    FALLBACK_CAMERA_OBJ_TAG | id
}

fn decode_fb_object(doc: &Document, id: u32) -> Result<FbObject> {
    let deleted = fallback_deleted(doc)?;
    if deleted.contains(&id) {
        return Err(invalid("object was deleted"));
    }
    if id & FALLBACK_LIGHT_OBJ_TAG != 0 {
        let idx = id & !FALLBACK_LIGHT_OBJ_TAG;
        if (idx as usize) < doc.film.lights.len() {
            Ok(FbObject::Light(idx))
        } else {
            Err(invalid("unknown object id"))
        }
    } else if id & FALLBACK_CAMERA_OBJ_TAG != 0 {
        let idx = id & !FALLBACK_CAMERA_OBJ_TAG;
        let cams = fallback_loaded_cameras(doc)?;
        if (idx as usize) < cams.list.len() {
            Ok(FbObject::Camera(idx))
        } else {
            Err(invalid("unknown object id"))
        }
    } else if (id as usize) < doc.scene.meshes.len() {
        Ok(FbObject::Mesh(id))
    } else {
        Err(invalid("unknown object id"))
    }
}

fn fallback_mesh_world_matrix(doc: &Document, id: u32) -> Result<Mat4> {
    if (id as usize) >= doc.scene.meshes.len() {
        return Err(invalid("mesh index"));
    }
    let mut chain = Vec::new();
    let mut seen = HashSet::new();
    let mut cur = id;
    loop {
        if !seen.insert(cur) {
            return Err(invalid("cyclic parenting"));
        }
        chain.push(cur);
        match doc.film.parents.get(&cur) {
            Some(&parent) => cur = parent,
            None => break,
        }
    }
    let mut matrix = Mat4::IDENTITY;
    for node in chain.into_iter().rev() {
        let mesh = doc
            .scene
            .meshes
            .get(node as usize)
            .ok_or_else(|| invalid("parent mesh index"))?;
        matrix *= scene::mat4_from_transform(&mesh.transform).map_err(eng_fail)?;
    }
    Ok(matrix)
}

fn fallback_bounds(doc: &mut Document, id: u32, evaluated: bool) -> Result<BaBounds> {
    if !matches!(decode_fb_object(doc, id)?, FbObject::Mesh(_)) {
        return Err(invalid("object has no bounds"));
    }
    let mesh_id = id as usize;
    if mesh_id >= doc.scene.meshes.len() {
        return Err(invalid("mesh index"));
    }
    let (positions, matrix) = if evaluated {
        let frame = doc.film.frame;
        let Document { film, scene, .. } = doc;
        let sample = film.geometry(&*scene, frame)?;
        let mesh = sample
            .meshes
            .get(mesh_id)
            .ok_or_else(|| invalid("mesh index"))?;
        let matrix = scene::mat4_from_transform(&mesh.transform).map_err(eng_fail)?;
        (mesh.geometry.positions.clone(), matrix)
    } else {
        let mesh = &doc.scene.meshes[mesh_id];
        let matrix = fallback_mesh_world_matrix(doc, id)?;
        (mesh.geometry.positions.clone(), matrix)
    };
    if positions.is_empty() {
        return Err(invalid("object has no vertices"));
    }
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for p in positions {
        let q = matrix.transform_point3(Vec3::from(p));
        let arr = q.to_array();
        if !arr.iter().all(|v| v.is_finite()) {
            return Err(invalid("non-finite object bounds"));
        }
        for axis in 0..3 {
            min[axis] = min[axis].min(arr[axis]);
            max[axis] = max[axis].max(arr[axis]);
        }
    }
    Ok(BaBounds { min, max })
}

fn fallback_translate_mesh_world(doc: &mut Document, id: u32, delta: Vec3) -> Result {
    if !delta.is_finite() {
        return Err(invalid("non-finite translation"));
    }
    let local_delta = match doc.film.parents.get(&id).copied() {
        Some(parent) => {
            let parent_world = fallback_mesh_world_matrix(doc, parent)?;
            if parent_world.determinant().abs() <= 1e-12 {
                return Err(invalid("parent transform is not invertible"));
            }
            parent_world.inverse().transform_vector3(delta)
        }
        None => delta,
    };
    if (id as usize) >= doc.scene.meshes.len() {
        return Err(invalid("mesh index"));
    }
    let loc = &mut doc.scene.meshes[id as usize].transform.location;
    loc[0] += local_delta.x;
    loc[1] += local_delta.y;
    loc[2] += local_delta.z;
    super::check_finite3(*loc, "location")?;
    Ok(())
}

fn fallback_object_transform(doc: &Document, id: u32) -> Result<ba_data_abi::blend::writer::Transform> {
    match decode_fb_object(doc, id)? {
        FbObject::Mesh(mesh_id) => Ok(doc
            .scene
            .meshes
            .get(mesh_id as usize)
            .ok_or_else(|| invalid("mesh index"))?
            .transform
            .clone()),
        FbObject::Light(light_id) => Ok(doc
            .film
            .lights
            .get(light_id as usize)
            .ok_or_else(|| invalid("light id out of range"))?
            .0
            .clone()),
        FbObject::Camera(cam_id) => {
            let cams = fallback_loaded_cameras(doc)?;
            let cam = cams
                .list
                .get(cam_id as usize)
                .ok_or_else(|| invalid("camera id out of range"))?;
            Ok(cam.transform())
        }
    }
}

fn fallback_set_object_transform(
    doc: &mut Document,
    id: u32,
    transform: ba_data_abi::blend::writer::Transform,
) -> Result {
    match decode_fb_object(doc, id)? {
        FbObject::Mesh(mesh_id) => {
            doc.scene
                .meshes
                .get_mut(mesh_id as usize)
                .ok_or_else(|| invalid("mesh index"))?
                .transform = transform;
        }
        FbObject::Light(light_id) => {
            let idx = light_id as usize;
            doc.film
                .lights
                .get_mut(idx)
                .ok_or_else(|| invalid("light id out of range"))?
                .0 = transform.clone();
            if idx == 0 {
                doc.scene.light = transform;
            }
        }
        FbObject::Camera(cam_id) => {
            let mut cams = fallback_loaded_cameras(doc)?;
            let idx = cam_id as usize;
            if idx >= cams.list.len() {
                return Err(invalid("camera id out of range"));
            }
            let cam = &mut cams.list[idx];
            cam.location = transform.location;
            cam.rotation = transform.rotation;
            cam.scale = transform.scale;
            if cams.active == cam_id {
                fallback_sync_active_camera(doc, &cams)?;
            }
            fallback_store_cameras(doc, &cams)?;
        }
    }
    doc.edited = true;
    Ok(())
}

fn fallback_object_name(doc: &Document, id: u32) -> Result<String> {
    match decode_fb_object(doc, id)? {
        FbObject::Mesh(mesh_id) => Ok(doc
            .scene
            .meshes
            .get(mesh_id as usize)
            .ok_or_else(|| invalid("mesh index"))?
            .name
            .clone()),
        FbObject::Light(light_id) => fallback_light_name(doc, light_id),
        FbObject::Camera(cam_id) => {
            let cams = fallback_loaded_cameras(doc)?;
            Ok(cams
                .list
                .get(cam_id as usize)
                .ok_or_else(|| invalid("camera id out of range"))?
                .name
                .clone())
        }
    }
}

fn fallback_live_meshes(doc: &Document) -> Result<Vec<u32>> {
    let deleted = fallback_deleted(doc)?;
    Ok((0..doc.scene.meshes.len() as u32)
        .filter(|id| !deleted.contains(id))
        .collect())
}

fn fallback_all_objects(doc: &Document) -> Result<Vec<u32>> {
    let deleted = fallback_deleted(doc)?;
    let mut ids = fallback_live_meshes(doc)?;
    let light_names = fallback_light_names(doc)?;
    for i in 0..light_names.len() {
        let id = encode_light_object(i as u32);
        if !deleted.contains(&id) {
            ids.push(id);
        }
    }
    let cams = fallback_loaded_cameras(doc)?;
    for i in 0..cams.list.len() {
        let id = encode_camera_object(i as u32);
        if !deleted.contains(&id) {
            ids.push(id);
        }
    }
    Ok(ids)
}

fn fallback_find_object(doc: &Document, name: &str) -> Result<u32> {
    for id in fallback_all_objects(doc)? {
        if fallback_object_name(doc, id)? == name {
            return Ok(id);
        }
    }
    Err(invalid("unknown object name"))
}

fn fallback_pattern_matches(pattern: Option<&str>, text: &str) -> bool {
    pattern.is_none_or(|p| super::glob_match(p, text))
}

fn default_shape_key_name(index: usize) -> String {
    if index == 0 {
        "Basis".to_owned()
    } else {
        format!("Key.{index:03}")
    }
}

fn fallback_shape_key_names(doc: &Document, mesh_id: u32) -> Result<Vec<String>> {
    let count = doc
        .film
        .objects
        .shapes
        .get(&mesh_id)
        .map_or(0, |keys| keys.len());
    let slot = format!("shape_keys:{mesh_id}");
    let mut names: Vec<String> = meta_read::<Vec<String>>(doc, &slot)?.unwrap_or_default();
    while names.len() < count {
        names.push(default_shape_key_name(names.len()));
    }
    names.truncate(count);
    Ok(names)
}

fn fallback_store_shape_key_names(doc: &mut Document, mesh_id: u32, names: &[String]) -> Result {
    meta_write(doc, &format!("shape_keys:{mesh_id}"), &names.to_vec())
}

fn material_default_float(param: u32) -> Result<f32> {
    Ok(match param {
        MAT_METALLIC => 0.0,
        MAT_ROUGHNESS => 0.5,
        MAT_IOR => 1.5,
        MAT_ALPHA => 1.0,
        MAT_SUBSURFACE => 0.0,
        MAT_SUBSURFACE_SCALE => 0.005,
        MAT_SPECULAR => 0.5,
        MAT_ANISOTROPIC => 0.0,
        MAT_TRANSMISSION => 0.0,
        MAT_COAT => 0.0,
        MAT_COAT_ROUGHNESS => 0.03,
        MAT_COAT_IOR => 1.5,
        MAT_SHEEN => 0.0,
        MAT_SHEEN_ROUGHNESS => 0.5,
        MAT_EMISSION_STRENGTH => 0.0,
        MAT_THIN_FILM_THICKNESS => 0.0,
        MAT_THIN_FILM_IOR => 1.33,
        MAT_DIFFUSE_ROUGHNESS => 0.0,
        _ => return Err(invalid("unknown material float parameter")),
    })
}

fn material_default_color(param: u32) -> Result<[f32; 4]> {
    Ok(match param {
        MAT_BASE_COLOR => [0.8, 0.8, 0.8, 1.0],
        MAT_EMISSION_COLOR => [0.0, 0.0, 0.0, 1.0],
        MAT_SPECULAR_TINT | MAT_COAT_TINT | MAT_SHEEN_TINT => [1.0, 1.0, 1.0, 1.0],
        MAT_SUBSURFACE_RADIUS => [1.0, 0.2, 0.1, 1.0],
        _ => return Err(invalid("unknown material color parameter")),
    })
}

fn material_float_socket(param: u32) -> Result<&'static str> {
    Ok(match param {
        MAT_METALLIC => "Metallic",
        MAT_ROUGHNESS => "Roughness",
        MAT_IOR => "IOR",
        MAT_ALPHA => "Alpha",
        MAT_SUBSURFACE => "Subsurface Weight",
        MAT_SUBSURFACE_SCALE => "Subsurface Scale",
        MAT_SPECULAR => "Specular IOR Level",
        MAT_ANISOTROPIC => "Anisotropic",
        MAT_TRANSMISSION => "Transmission Weight",
        MAT_COAT => "Coat Weight",
        MAT_COAT_ROUGHNESS => "Coat Roughness",
        MAT_COAT_IOR => "Coat IOR",
        MAT_SHEEN => "Sheen Weight",
        MAT_SHEEN_ROUGHNESS => "Sheen Roughness",
        MAT_EMISSION_STRENGTH => "Emission Strength",
        MAT_THIN_FILM_THICKNESS => "Thin Film Thickness",
        MAT_THIN_FILM_IOR => "Thin Film IOR",
        MAT_DIFFUSE_ROUGHNESS => "Diffuse Roughness",
        _ => return Err(invalid("unknown material float parameter")),
    })
}

fn material_color_socket(param: u32) -> Result<&'static str> {
    Ok(match param {
        MAT_BASE_COLOR => "Base Color",
        MAT_EMISSION_COLOR => "Emission Color",
        MAT_SPECULAR_TINT => "Specular Tint",
        MAT_COAT_TINT => "Coat Tint",
        MAT_SHEEN_TINT => "Sheen Tint",
        MAT_SUBSURFACE_RADIUS => "Subsurface Radius",
        _ => return Err(invalid("unknown material color parameter")),
    })
}

fn mat_param_slot(prefix: &str, mat_id: u32, param: u32) -> String {
    format!("{prefix}:{mat_id}:{param}")
}

fn read_f32_sidecar(doc: &Document, slot: &str) -> Option<f32> {
    let bytes = meta_slot(doc, slot)?;
    let arr: [u8; 4] = bytes.get(..4)?.try_into().ok()?;
    let value = f32::from_le_bytes(arr);
    value.is_finite().then_some(value)
}

fn write_f32_sidecar(doc: &mut Document, slot: &str, value: f32) {
    set_meta_bytes(doc, slot.to_owned(), value.to_le_bytes().to_vec());
}

fn read_color_sidecar(doc: &Document, slot: &str) -> Option<[f32; 4]> {
    let bytes = meta_slot(doc, slot)?;
    if bytes.len() != 16 {
        return None;
    }
    let mut out = [0.0f32; 4];
    for (i, item) in out.iter_mut().enumerate() {
        let arr: [u8; 4] = bytes[i * 4..i * 4 + 4].try_into().ok()?;
        *item = f32::from_le_bytes(arr);
    }
    out.iter().all(|v| v.is_finite()).then_some(out)
}

fn write_color_sidecar(doc: &mut Document, slot: &str, value: [f32; 4]) {
    let mut bytes = Vec::with_capacity(16);
    for channel in value {
        bytes.extend_from_slice(&channel.to_le_bytes());
    }
    set_meta_bytes(doc, slot.to_owned(), bytes);
}

/// # Safety
/// See `include/baku.h` for required output pointer and string lifetimes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_open_native(path: *const c_char, out: *mut u64) -> BaStatus {
    crate::boundary(|| {
        let out = pointer(out)?;
        let path = unsafe { path_text(path)? };
        let id = super::open_native_engine(&path)?;
        unsafe { out.write(id) };
        Ok(())
    })
}

/// # Safety
/// See `include/baku.h`; out points to one writable BaSceneInfo.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_info(scene: u64, out: *mut BaSceneInfo) -> BaStatus {
    crate::boundary(|| {
        let out = pointer(out)?;
        let info = if super::is_engine_scene(scene) {
            super::with_engine(scene, super::scene_ops::scene_info)?
        } else {
            with(&SCENES, scene, |doc| {
                let objects = fallback_all_objects(doc)?;
                let mut mesh_count = 0u32;
                let mut light_count = 0u32;
                let mut camera_count = 0u32;
                for &id in &objects {
                    match decode_fb_object(doc, id)? {
                        FbObject::Mesh(_) => mesh_count += 1,
                        FbObject::Light(_) => light_count += 1,
                        FbObject::Camera(_) => camera_count += 1,
                    }
                }
                let material_count = doc.scene.materials.len() as u32;
                let cams = fallback_loaded_cameras(doc)?;
                let collection_count = 1u32;
                let frame_current = i32::try_from(doc.film.frame)
                    .map_err(|_| invalid("frame exceeds i32 range"))?;
                let (frame_start, frame_end) = fallback_frame_range(doc)?;
                let fps = fallback_fps(doc)?;
                let (has_active_camera, active_camera_id) =
                    if (cams.active as usize) < cams.list.len() {
                        (1, cams.active)
                    } else {
                        (0, u32::MAX)
                    };
                let mut bounds_min = [f32::INFINITY; 3];
                let mut bounds_max = [f32::NEG_INFINITY; 3];
                let mut has_bounds = false;
                let mut total_vertices = 0u64;
                let mut total_faces = 0u64;
                for &id in &objects {
                    let FbObject::Mesh(mesh_id) = decode_fb_object(doc, id)? else {
                        continue;
                    };
                    let (vertices, faces, hidden, has_positions) = {
                        let mesh = &doc.scene.meshes[mesh_id as usize];
                        (
                            mesh.geometry.positions.len() as u64,
                            mesh.geometry.face_offsets.len().saturating_sub(1) as u64,
                            doc.film.hidden.contains(&mesh_id),
                            !mesh.geometry.positions.is_empty(),
                        )
                    };
                    total_vertices = total_vertices.saturating_add(vertices);
                    total_faces = total_faces.saturating_add(faces);
                    if !hidden && has_positions {
                        let b = fallback_bounds(doc, id, false)?;
                        for axis in 0..3 {
                            bounds_min[axis] = bounds_min[axis].min(b.min[axis]);
                            bounds_max[axis] = bounds_max[axis].max(b.max[axis]);
                        }
                        has_bounds = true;
                    }
                }
                Ok(BaSceneInfo {
                    object_count: objects.len() as u32,
                    mesh_count,
                    material_count,
                    light_count,
                    camera_count,
                    collection_count,
                    frame_current,
                    frame_start,
                    frame_end,
                    fps: fps.fps,
                    fps_base: fps.fps_base,
                    has_active_camera,
                    active_camera_id,
                    has_bounds: u32::from(has_bounds),
                    bounds_min: if has_bounds { bounds_min } else { [0.0; 3] },
                    bounds_max: if has_bounds { bounds_max } else { [0.0; 3] },
                    total_vertices,
                    total_faces,
                    is_engine_backed: 0,
                    _pad: 0,
                })
            })?
        };
        unsafe { out.write(info) };
        Ok(())
    })
}

/// # Safety
/// See `include/baku.h`; out_frame points to one writable i32.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_get_frame(scene: u64, out_frame: *mut i32) -> BaStatus {
    crate::boundary(|| {
        let out_frame = pointer(out_frame)?;
        let frame = if super::is_engine_scene(scene) {
            super::with_engine(scene, |ctx| super::scene_ops::get_frame(ctx))?
        } else {
            with(&SCENES, scene, |doc| {
                i32::try_from(doc.film.frame).map_err(|_| invalid("frame exceeds i32 range"))
            })?
        };
        unsafe { out_frame.write(frame) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_scene_set_frame_range(scene: u64, start: i32, end: i32) -> BaStatus {
    crate::boundary(|| {
        if start < 0 || end < start {
            return Err(invalid(&format!(
                "the frame range is {start} to {end} | fix: pass a first frame of 0 or more, then a last frame at or after it"
            )));
        }
        if super::is_engine_scene(scene) {
            return super::with_engine(scene, |ctx| {
                super::scene_ops::set_frame_range(ctx, start, end)
            });
        }
        with(&SCENES, scene, |doc| {
            meta_write(doc, SLOT_FRAME_RANGE, &[start, end])?;
            doc.edited = true;
            Ok(())
        })
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_scene_set_fps(scene: u64, fps: u32, fps_base: f32) -> BaStatus {
    crate::boundary(|| {
        if fps == 0 {
            return Err(invalid("the frame rate is 0 | fix: pass 1 or more frames per second, such as 24"));
        }
        crate::above_zero("fps_base", fps_base)?;
        if super::is_engine_scene(scene) {
            return super::with_engine(scene, |ctx| super::scene_ops::set_fps(ctx, fps, fps_base));
        }
        with(&SCENES, scene, |doc| {
            meta_write(doc, SLOT_FPS, &FallbackFps { fps, fps_base })?;
            doc.edited = true;
            Ok(())
        })
    })
}

/// # Safety
/// See `include/baku.h`; name is a readable UTF-8 C string and out_id is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_find_object(
    scene: u64,
    name: *const c_char,
    out_id: *mut u32,
) -> BaStatus {
    crate::boundary(|| {
        let out = pointer(out_id)?;
        let name = unsafe { text(name)? };
        let id = if super::is_engine_scene(scene) {
            super::with_engine(scene, |ctx| super::scene_ops::find_object(ctx, &name))?
        } else {
            with(&SCENES, scene, |doc| fallback_find_object(doc, &name))?
        };
        unsafe { out.write(id) };
        Ok(())
    })
}

/// # Safety
/// See `include/baku.h`; pattern is optional, out_ids/out_len follow the buffer protocol.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_objects(
    scene: u64,
    pattern: *const c_char,
    out_ids: *mut u32,
    cap: usize,
    out_len: *mut usize,
) -> BaStatus {
    crate::boundary(|| {
        let pattern = unsafe { super::optional_cstr(pattern) }?.map(str::to_owned);
        let ids = if super::is_engine_scene(scene) {
            super::with_engine(scene, |ctx| {
                super::scene_ops::objects(ctx, pattern.as_deref().unwrap_or(""))
            })?
        } else {
            with(&SCENES, scene, |doc| {
                let mut ids = Vec::new();
                for id in fallback_all_objects(doc)? {
                    let name = fallback_object_name(doc, id)?;
                    if fallback_pattern_matches(pattern.as_deref(), &name) {
                        ids.push(id);
                    }
                }
                Ok(ids)
            })?
        };
        out_u32(&ids, out_ids, cap, out_len)
    })
}

/// # Safety
/// See `include/baku.h`; out_ids/out_len follow the buffer protocol.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_selected(
    scene: u64,
    out_ids: *mut u32,
    cap: usize,
    out_len: *mut usize,
) -> BaStatus {
    crate::boundary(|| {
        let ids = if super::is_engine_scene(scene) {
            super::with_engine(scene, super::scene_ops::selected)?
        } else {
            with(&SCENES, scene, |doc| {
                let deleted = fallback_deleted(doc)?;
                let mut ids = fallback_selection(doc)?;
                ids.retain(|id| !deleted.contains(id) && decode_fb_object(doc, *id).is_ok());
                Ok(ids)
            })?
        };
        out_u32(&ids, out_ids, cap, out_len)
    })
}

/// # Safety
/// See `include/baku.h`; ids borrows count entries.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_set_selected(
    scene: u64,
    ids: *const u32,
    count: usize,
    active_id: u32,
) -> BaStatus {
    crate::boundary(|| {
        let ids = unsafe { slice(ids, count) }?.to_vec();
        if super::is_engine_scene(scene) {
            return super::with_engine(scene, |ctx| {
                super::scene_ops::set_selected(ctx, &ids, active_id)
            });
        }
        with(&SCENES, scene, |doc| {
            let mut seen = HashSet::new();
            for &id in &ids {
                if !seen.insert(id) {
                    return Err(invalid("duplicate selected object id"));
                }
                decode_fb_object(doc, id)?;
            }
            if active_id != u32::MAX {
                decode_fb_object(doc, active_id)?;
            }
            fallback_store_selection(doc, ids)?;
            doc.edited = true;
            Ok(())
        })
    })
}

/// # Safety
/// See `include/baku.h`; name is readable and out_id is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_find_collection(
    scene: u64,
    name: *const c_char,
    out_id: *mut u32,
) -> BaStatus {
    crate::boundary(|| {
        let out = pointer(out_id)?;
        let name = unsafe { text(name)? };
        let id = if super::is_engine_scene(scene) {
            super::with_engine(scene, |ctx| super::scene_ops::find_collection(ctx, &name))?
        } else {
            with(&SCENES, scene, |_doc| {
                if name == "Scene Collection" {
                    Ok(0u32)
                } else {
                    Err(invalid("unknown collection name"))
                }
            })?
        };
        unsafe { out.write(id) };
        Ok(())
    })
}

/// # Safety
/// See `include/baku.h`; out_ids/out_len follow the buffer protocol.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_collections(
    scene: u64,
    out_ids: *mut u32,
    cap: usize,
    out_len: *mut usize,
) -> BaStatus {
    crate::boundary(|| {
        let ids = if super::is_engine_scene(scene) {
            super::with_engine(scene, super::scene_ops::collections)?
        } else {
            with(&SCENES, scene, |_doc| Ok(vec![0u32]))?
        };
        out_u32(&ids, out_ids, cap, out_len)
    })
}

/// # Safety
/// See `include/baku.h`; out_buf/out_len follow the buffer protocol.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_collection_name(
    scene: u64,
    id: u32,
    out_buf: *mut u8,
    cap: usize,
    out_len: *mut usize,
) -> BaStatus {
    crate::boundary(|| {
        let name = if super::is_engine_scene(scene) {
            super::with_engine(scene, |ctx| super::scene_ops::collection_name(ctx, id))?
        } else {
            with(&SCENES, scene, |_doc| {
                if id == 0 {
                    Ok("Scene Collection".to_owned())
                } else {
                    Err(invalid("unknown collection id"))
                }
            })?
        };
        out_bytes(name.as_bytes(), out_buf, cap, out_len)
    })
}

/// # Safety
/// See `include/baku.h`; out_ids/out_len follow the buffer protocol.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_collection_objects(
    scene: u64,
    id: u32,
    recursive: u32,
    out_ids: *mut u32,
    cap: usize,
    out_len: *mut usize,
) -> BaStatus {
    crate::boundary(|| {
        let ids = if super::is_engine_scene(scene) {
            super::with_engine(scene, |ctx| {
                super::scene_ops::collection_objects(ctx, id, recursive != 0)
            })?
        } else {
            with(&SCENES, scene, |doc| {
                if id != 0 {
                    return Err(invalid("unknown collection id"));
                }
                fallback_all_objects(doc)
            })?
        };
        out_u32(&ids, out_ids, cap, out_len)
    })
}

/// # Safety
/// See `include/baku.h`; out_ids/out_len follow the buffer protocol.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_materials(
    scene: u64,
    out_ids: *mut u32,
    cap: usize,
    out_len: *mut usize,
) -> BaStatus {
    crate::boundary(|| {
        let ids = if super::is_engine_scene(scene) {
            super::with_engine(scene, super::scene_ops::materials)?
        } else {
            with(&SCENES, scene, |doc| {
                Ok((0..doc.scene.materials.len() as u32).collect::<Vec<_>>())
            })?
        };
        out_u32(&ids, out_ids, cap, out_len)
    })
}

/// # Safety
/// See `include/baku.h`; out_ids/out_len follow the buffer protocol.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_lights(
    scene: u64,
    out_ids: *mut u32,
    cap: usize,
    out_len: *mut usize,
) -> BaStatus {
    crate::boundary(|| {
        let ids = if super::is_engine_scene(scene) {
            super::with_engine(scene, super::scene_ops::lights)?
        } else {
            with(&SCENES, scene, |doc| {
                let deleted = fallback_deleted(doc)?;
                let mut ids = Vec::new();
                for i in 0..doc.film.lights.len() as u32 {
                    if !deleted.contains(&encode_light_object(i)) {
                        ids.push(i);
                    }
                }
                Ok(ids)
            })?
        };
        out_u32(&ids, out_ids, cap, out_len)
    })
}

/// # Safety
/// See `include/baku.h`; out_ids/out_len follow the buffer protocol.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_cameras(
    scene: u64,
    out_ids: *mut u32,
    cap: usize,
    out_len: *mut usize,
) -> BaStatus {
    crate::boundary(|| {
        let ids = if super::is_engine_scene(scene) {
            super::with_engine(scene, super::scene_ops::cameras)?
        } else {
            with(&SCENES, scene, |doc| {
                let cams = fallback_loaded_cameras(doc)?;
                let deleted = fallback_deleted(doc)?;
                let mut ids = Vec::new();
                for i in 0..cams.list.len() as u32 {
                    if !deleted.contains(&encode_camera_object(i)) {
                        ids.push(i);
                    }
                }
                Ok(ids)
            })?
        };
        out_u32(&ids, out_ids, cap, out_len)
    })
}

/// # Safety
/// See `include/baku.h`; blend_path and name are readable C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_link_asset(
    scene: u64,
    blend_path: *const c_char,
    name: *const c_char,
    make_override: u32,
    out_ids: *mut u32,
    cap: usize,
    out_len: *mut usize,
) -> BaStatus {
    crate::boundary(|| {
        let blend_path = unsafe { path_text(blend_path)? };
        let name = unsafe { text(name)? };
        if !super::is_engine_scene(scene) {
            return Err((
                BaStatus::Engine,
                "library linking with overrides requires an engine-backed scene (ba run or ba_scene_open_native)".into(),
            ));
        }
        pointer(out_len)?;
        let arguments = [blend_path.as_bytes(), name.as_bytes(), &make_override.to_le_bytes()];
        crate::reply::once(
            crate::reply::call("ba_scene_link_asset", scene, &arguments),
            || {
                super::with_engine(scene, |ctx| {
                    super::spatial_render::link_asset(ctx, &blend_path, &name, make_override != 0)
                })
            },
            |ids: &Vec<u32>| out_u32(ids, out_ids, cap, out_len),
        )
    })
}

/// # Safety
/// See `include/baku.h`; out_buf/out_len follow the buffer protocol.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_object_name(
    scene: u64,
    id: u32,
    out_buf: *mut u8,
    cap: usize,
    out_len: *mut usize,
) -> BaStatus {
    crate::boundary(|| {
        let name = if super::is_engine_scene(scene) {
            super::with_engine(scene, |ctx| super::object_ops::name(ctx, id))?
        } else {
            with(&SCENES, scene, |doc| fallback_object_name(doc, id))?
        };
        out_bytes(name.as_bytes(), out_buf, cap, out_len)
    })
}

fn fallback_unique_object_name(doc: &Document, base: &str) -> Result<String> {
    let mut names = Vec::new();
    for id in fallback_all_objects(doc)? {
        names.push(fallback_object_name(doc, id)?);
    }
    Ok(unique_name_in_list(base, &names))
}

fn fallback_delete_object(doc: &mut Document, id: u32) -> Result {
    match decode_fb_object(doc, id)? {
        FbObject::Mesh(mesh_id) => {
            fallback_mark_deleted(doc, id)?;
            doc.film.hidden.insert(mesh_id);
            doc.film
                .parents
                .retain(|child, parent| *child != id && *parent != id);
            let mut selection = fallback_selection(doc)?;
            selection.retain(|selected| *selected != id);
            fallback_store_selection(doc, selection)?;
        }
        FbObject::Light(light_id) => {
            fallback_mark_deleted(doc, id)?;
            let idx = light_id as usize;
            if let Some((_, lamp)) = doc.film.lights.get_mut(idx) {
                lamp.energy = 0.0;
            }
            if light_id == 0 {
                doc.scene.energy = 0.0;
            }
        }
        FbObject::Camera(cam_id) => {
            fallback_mark_deleted(doc, id)?;
            let mut cams = fallback_loaded_cameras(doc)?;
            if cams.active == cam_id {
                cams.active = u32::MAX;
                fallback_store_cameras(doc, &cams)?;
            }
        }
    }
    doc.edited = true;
    Ok(())
}

fn fallback_duplicate_object(
    doc: &mut Document,
    id: u32,
    new_name: Option<&str>,
    _linked_data: u32,
) -> Result<u32> {
    let requested = new_name.filter(|name| !name.is_empty());
    match decode_fb_object(doc, id)? {
        FbObject::Mesh(mesh_id) => {
            let source = doc
                .scene
                .meshes
                .get(mesh_id as usize)
                .ok_or_else(|| invalid("mesh index"))?;
            let base = requested.unwrap_or(source.name.as_str()).to_owned();
            if matches!(base.as_str(), "Camera" | "Light") {
                return Err(invalid("invalid object name"));
            }
            let name = fallback_unique_object_name(doc, &base)?;
            let new_id = u32::try_from(doc.scene.meshes.len())
                .map_err(|_| invalid("mesh count overflow"))?;
            let geometry = source.geometry.clone();
            let transform = source.transform.clone();
            let smooth = doc.film.smooth.get(&mesh_id).copied();
            let modifiers = doc.film.modifiers.get(&mesh_id).cloned();
            let shapes = doc.film.objects.shapes.get(&mesh_id).cloned();
            let shape_names = fallback_shape_key_names(doc, mesh_id)?;
            let attrs: Vec<_> = doc
                .film
                .objects
                .attrs
                .iter()
                .filter(|((mesh, _), _)| *mesh == mesh_id)
                .map(|((_, name), value)| (name.clone(), value.clone()))
                .collect();
            let vertex_groups: Vec<(String, Vec<f32>)> = doc
                .film
                .objects
                .vertex_groups
                .iter()
                .filter(|((mesh, _), _)| *mesh == mesh_id)
                .map(|((_, name), value)| (name.clone(), value.clone()))
                .collect();
            let creases = doc.film.objects.creases.get(&mesh_id).cloned();
            let sharp_edges = doc.film.objects.sharp_edges.get(&mesh_id).cloned();
            let curves = doc.film.objects.curves.get(&mesh_id).cloned();
            let cloth = doc.film.objects.cloth.get(&mesh_id).cloned();
            let rigid = doc.film.objects.rigid.get(&mesh_id).cloned();
            let visibility = doc.film.objects.visibility.get(&mesh_id).copied();
            let parent = doc.film.parents.get(&mesh_id).copied();
            doc.scene.meshes.push(ba_data_abi::blend::writer::MeshObject {
                name,
                transform,
                geometry,
            });
            if let Some(angle) = smooth {
                doc.film.smooth.insert(new_id, angle);
            }
            if let Some(entries) = modifiers {
                doc.film.modifiers.insert(new_id, entries);
            }
            if let Some(keys) = shapes {
                doc.film.objects.shapes.insert(new_id, keys);
                fallback_store_shape_key_names(doc, new_id, &shape_names)?;
            }
            for (name, value) in attrs {
                doc.film.objects.attrs.insert((new_id, name), value);
            }
            for (name, value) in vertex_groups {
                doc.film.objects.vertex_groups.insert((new_id, name), value);
            }
            if let Some(value) = creases {
                doc.film.objects.creases.insert(new_id, value);
            }
            if let Some(value) = sharp_edges {
                doc.film.objects.sharp_edges.insert(new_id, value);
            }
            if let Some(value) = curves {
                doc.film.objects.curves.insert(new_id, value);
            }
            if let Some(value) = cloth {
                doc.film.objects.cloth.insert(new_id, value);
            }
            if let Some(value) = rigid {
                doc.film.objects.rigid.insert(new_id, value);
            }
            if let Some(value) = visibility {
                doc.film.objects.visibility.insert(new_id, value);
            }
            if let Some(parent) = parent {
                doc.film.parents.insert(new_id, parent);
            }
            doc.edited = true;
            Ok(new_id)
        }
        FbObject::Light(light_id) => {
            let source = doc
                .film
                .lights
                .get(light_id as usize)
                .cloned()
                .ok_or_else(|| invalid("light id out of range"))?;
            let base = match requested {
                Some(name) => name.to_owned(),
                None => fallback_light_name(doc, light_id)?,
            };
            let name = fallback_unique_object_name(doc, &base)?;
            let new_id = u32::try_from(doc.film.lights.len())
                .map_err(|_| invalid("light count overflow"))?;
            doc.film.lights.push(source);
            let mut names = fallback_light_names(doc)?;
            if names.len() < doc.film.lights.len() {
                names.push(name);
            } else if let Some(slot) = names.get_mut(new_id as usize) {
                *slot = name;
            }
            fallback_store_light_names(doc, &names)?;
            doc.edited = true;
            Ok(encode_light_object(new_id))
        }
        FbObject::Camera(cam_id) => {
            let mut cams = fallback_loaded_cameras(doc)?;
            let source = cams
                .list
                .get(cam_id as usize)
                .cloned()
                .ok_or_else(|| invalid("camera id out of range"))?;
            let base = requested
                .map(str::to_owned)
                .unwrap_or_else(|| source.name.clone());
            let name = fallback_unique_object_name(doc, &base)?;
            let new_id =
                u32::try_from(cams.list.len()).map_err(|_| invalid("camera count overflow"))?;
            let mut copy = source;
            copy.name = name;
            cams.list.push(copy);
            fallback_store_cameras(doc, &cams)?;
            doc.edited = true;
            Ok(encode_camera_object(new_id))
        }
    }
}

fn fallback_align_delta(
    mode: u32,
    source_min: f32,
    source_max: f32,
    target_min: f32,
    target_max: f32,
) -> Result<f32> {
    Ok(match mode {
        ALIGN_CENTER => (target_min + target_max) * 0.5 - (source_min + source_max) * 0.5,
        ALIGN_MIN => target_min - source_min,
        ALIGN_MAX => target_max - source_max,
        ALIGN_MIN_TO_MAX => target_max - source_min,
        ALIGN_MAX_TO_MIN => target_min - source_max,
        _ => return Err(invalid("unknown align mode")),
    })
}

fn fallback_place_on(doc: &mut Document, id: u32, target_id: u32, gap: f32) -> Result {
    super::check_finite(gap, "gap")?;
    if !matches!(decode_fb_object(doc, id)?, FbObject::Mesh(_))
        || !matches!(decode_fb_object(doc, target_id)?, FbObject::Mesh(_))
    {
        return Err(invalid("place_on requires mesh objects"));
    }
    if id == target_id {
        return Err(invalid("cannot place an object on itself"));
    }
    let source = fallback_bounds(doc, id, true)?;
    let target = fallback_bounds(doc, target_id, true)?;
    let delta = Vec3::new(0.0, 0.0, target.max[2] + gap - source.min[2]);
    fallback_translate_mesh_world(doc, id, delta)?;
    doc.edited = true;
    Ok(())
}

fn fallback_align_to(
    doc: &mut Document,
    id: u32,
    target_id: u32,
    axis_mask: u32,
    mode: u32,
) -> Result {
    if axis_mask == 0 || axis_mask > 7 {
        return Err(invalid("axis_mask must be a nonzero X/Y/Z bitmask"));
    }
    if mode > ALIGN_MAX_TO_MIN {
        return Err(invalid("unknown align mode"));
    }
    if !matches!(decode_fb_object(doc, id)?, FbObject::Mesh(_))
        || !matches!(decode_fb_object(doc, target_id)?, FbObject::Mesh(_))
    {
        return Err(invalid("align_to requires mesh objects"));
    }
    if id == target_id {
        return Err(invalid("cannot align an object to itself"));
    }
    let source = fallback_bounds(doc, id, true)?;
    let target = fallback_bounds(doc, target_id, true)?;
    let mut delta = Vec3::ZERO;
    for axis in 0..3 {
        if axis_mask & (1 << axis) == 0 {
            continue;
        }
        let shift = fallback_align_delta(
            mode,
            source.min[axis],
            source.max[axis],
            target.min[axis],
            target.max[axis],
        )?;
        match axis {
            0 => delta.x = shift,
            1 => delta.y = shift,
            _ => delta.z = shift,
        }
    }
    fallback_translate_mesh_world(doc, id, delta)?;
    doc.edited = true;
    Ok(())
}

/// # Safety
/// See `include/baku.h`; out_kind points to one writable u32.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_object_kind(scene: u64, id: u32, out_kind: *mut u32) -> BaStatus {
    crate::boundary(|| {
        let out = pointer(out_kind)?;
        let kind = if super::is_engine_scene(scene) {
            super::with_engine(scene, |ctx| super::object_ops::kind(ctx, id))?
        } else {
            with(&SCENES, scene, |doc| {
                Ok(match decode_fb_object(doc, id)? {
                    FbObject::Mesh(_) => KIND_MESH,
                    FbObject::Light(_) => KIND_LIGHT,
                    FbObject::Camera(_) => KIND_CAMERA,
                })
            })?
        };
        unsafe { out.write(kind) };
        Ok(())
    })
}

/// # Safety
/// See `include/baku.h`; out points to one writable BaBounds.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_object_bounds(
    scene: u64,
    id: u32,
    evaluated: u32,
    out: *mut BaBounds,
) -> BaStatus {
    crate::boundary(|| {
        let out = pointer(out)?;
        let bounds = if super::is_engine_scene(scene) {
            super::with_engine(scene, |ctx| {
                super::object_ops::bounds(ctx, id, evaluated != 0)
            })?
        } else {
            with(&SCENES, scene, |doc| {
                fallback_bounds(doc, id, evaluated != 0)
            })?
        };
        unsafe { out.write(bounds) };
        Ok(())
    })
}

/// # Safety
/// See `include/baku.h`; out_xyz points to three writable floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_object_get_pos(scene: u64, id: u32, out_xyz: *mut f32) -> BaStatus {
    crate::boundary(|| {
        let value = if super::is_engine_scene(scene) {
            super::with_engine(scene, |ctx| super::object_ops::get_pos(ctx, id))?
        } else {
            with(&SCENES, scene, |doc| {
                Ok(fallback_object_transform(doc, id)?.location)
            })?
        };
        write_vec3(out_xyz, value)
    })
}

/// # Safety
/// See `include/baku.h`; out_xyz points to three writable floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_object_get_rot(scene: u64, id: u32, out_xyz: *mut f32) -> BaStatus {
    crate::boundary(|| {
        let value = if super::is_engine_scene(scene) {
            super::with_engine(scene, |ctx| super::object_ops::get_rot(ctx, id))?
        } else {
            with(&SCENES, scene, |doc| {
                Ok(fallback_object_transform(doc, id)?.rotation)
            })?
        };
        write_vec3(out_xyz, value)
    })
}

/// # Safety
/// See `include/baku.h`; out_xyz points to three writable floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_object_get_scale(scene: u64, id: u32, out_xyz: *mut f32) -> BaStatus {
    crate::boundary(|| {
        let value = if super::is_engine_scene(scene) {
            super::with_engine(scene, |ctx| super::object_ops::get_scale(ctx, id))?
        } else {
            with(&SCENES, scene, |doc| {
                Ok(fallback_object_transform(doc, id)?.scale)
            })?
        };
        write_vec3(out_xyz, value)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_object_move_by(scene: u64, id: u32, dx: f32, dy: f32, dz: f32) -> BaStatus {
    crate::boundary(|| {
        let delta = [dx, dy, dz];
        super::check_finite3(delta, "translation")?;
        if super::is_engine_scene(scene) {
            return super::with_engine(scene, |ctx| {
                super::object_ops::move_by(ctx, id, dx, dy, dz)
            });
        }
        with(&SCENES, scene, |doc| match decode_fb_object(doc, id)? {
            FbObject::Mesh(_) => {
                fallback_translate_mesh_world(doc, id, Vec3::from_array(delta))?;
                doc.edited = true;
                Ok(())
            }
            FbObject::Light(_) | FbObject::Camera(_) => {
                let mut transform = fallback_object_transform(doc, id)?;
                transform.location[0] += dx;
                transform.location[1] += dy;
                transform.location[2] += dz;
                super::check_finite3(transform.location, "location")?;
                fallback_set_object_transform(doc, id, transform)
            }
        })
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_object_rotate_by(
    scene: u64,
    id: u32,
    drx: f32,
    dry: f32,
    drz: f32,
) -> BaStatus {
    crate::boundary(|| {
        let delta = [drx, dry, drz];
        super::check_finite3(delta, "rotation")?;
        if super::is_engine_scene(scene) {
            return super::with_engine(scene, |ctx| {
                super::object_ops::rotate_by(ctx, id, drx, dry, drz)
            });
        }
        with(&SCENES, scene, |doc| {
            let mut transform = fallback_object_transform(doc, id)?;
            transform.rotation[0] += drx;
            transform.rotation[1] += dry;
            transform.rotation[2] += drz;
            super::check_finite3(transform.rotation, "rotation")?;
            fallback_set_object_transform(doc, id, transform)
        })
    })
}

/// # Safety
/// See `include/baku.h`; both output pointers must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_object_get_parent(
    scene: u64,
    id: u32,
    out_has_parent: *mut u32,
    out_parent_id: *mut u32,
) -> BaStatus {
    crate::boundary(|| {
        let has_out = pointer(out_has_parent)?;
        let id_out = pointer(out_parent_id)?;
        let (has, parent) = if super::is_engine_scene(scene) {
            super::with_engine(scene, |ctx| {
                Ok(match super::object_ops::get_parent(ctx, id)? {
                    Some(parent) => (1, parent),
                    None => (0, u32::MAX),
                })
            })?
        } else {
            with(&SCENES, scene, |doc| match decode_fb_object(doc, id)? {
                FbObject::Mesh(mesh_id) => match doc.film.parents.get(&mesh_id).copied() {
                    Some(parent) if (parent as usize) < doc.scene.meshes.len() => {
                        if decode_fb_object(doc, parent).is_err() {
                            Ok((0, u32::MAX))
                        } else {
                            Ok((1, parent))
                        }
                    }
                    _ => Ok((0, u32::MAX)),
                },
                _ => Ok((0, u32::MAX)),
            })?
        };
        unsafe {
            has_out.write(has);
            id_out.write(parent);
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_object_unparent(scene: u64, id: u32) -> BaStatus {
    crate::boundary(|| {
        if super::is_engine_scene(scene) {
            return super::with_engine(scene, |ctx| super::object_ops::unparent(ctx, id));
        }
        with(&SCENES, scene, |doc| {
            match decode_fb_object(doc, id)? {
                FbObject::Mesh(mesh_id) => {
                    doc.film.parents.remove(&mesh_id);
                }
                FbObject::Light(_) | FbObject::Camera(_) => {}
            }
            doc.edited = true;
            Ok(())
        })
    })
}

/// # Safety
/// See `include/baku.h`; out_ids/out_len follow the buffer protocol.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_object_children(
    scene: u64,
    id: u32,
    out_ids: *mut u32,
    cap: usize,
    out_len: *mut usize,
) -> BaStatus {
    crate::boundary(|| {
        let ids = if super::is_engine_scene(scene) {
            super::with_engine(scene, |ctx| super::object_ops::children(ctx, id))?
        } else {
            with(&SCENES, scene, |doc| match decode_fb_object(doc, id)? {
                FbObject::Mesh(mesh_id) => {
                    let mut children: Vec<u32> = doc
                        .film
                        .parents
                        .iter()
                        .filter_map(|(&child, &parent)| (parent == mesh_id).then_some(child))
                        .collect();
                    children.sort_unstable();
                    let mut ids = Vec::new();
                    for child in children {
                        if decode_fb_object(doc, child).is_ok() {
                            ids.push(child);
                        }
                    }
                    Ok(ids)
                }
                _ => Ok(Vec::new()),
            })?
        };
        out_u32(&ids, out_ids, cap, out_len)
    })
}

/// # Safety
/// See `include/baku.h`; new_name is optional and out_id must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_object_duplicate(
    scene: u64,
    id: u32,
    new_name: *const c_char,
    linked_data: u32,
    out_id: *mut u32,
) -> BaStatus {
    crate::boundary(|| {
        let out = pointer(out_id)?;
        let new_name = unsafe { super::optional_cstr(new_name) }?.map(str::to_owned);
        if new_name.as_deref() == Some("") {
            return Err(invalid("invalid object name"));
        }
        let new_id = if super::is_engine_scene(scene) {
            super::with_engine(scene, |ctx| {
                super::object_ops::duplicate(ctx, id, new_name.as_deref(), linked_data != 0)
            })?
        } else {
            with(&SCENES, scene, |doc| {
                fallback_duplicate_object(doc, id, new_name.as_deref(), linked_data)
            })?
        };
        unsafe { out.write(new_id) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_object_delete(scene: u64, id: u32) -> BaStatus {
    crate::boundary(|| {
        if super::is_engine_scene(scene) {
            return super::with_engine(scene, |ctx| super::object_ops::delete(ctx, id));
        }
        with(&SCENES, scene, |doc| fallback_delete_object(doc, id))
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_object_set_hidden(scene: u64, id: u32, hidden: u32) -> BaStatus {
    crate::boundary(|| {
        let hidden = hidden != 0;
        if super::is_engine_scene(scene) {
            return super::with_engine(scene, |ctx| super::object_ops::set_hidden(ctx, id, hidden));
        }
        with(&SCENES, scene, |doc| {
            match decode_fb_object(doc, id)? {
                FbObject::Mesh(mesh_id) => {
                    if hidden {
                        doc.film.hidden.insert(mesh_id);
                    } else {
                        doc.film.hidden.remove(&mesh_id);
                    }
                }
                FbObject::Light(_) | FbObject::Camera(_) => {
                    fallback_set_hidden_tag(doc, id, hidden)?;
                }
            }
            doc.edited = true;
            Ok(())
        })
    })
}

/// # Safety
/// See `include/baku.h`; out_hidden points to one writable u32.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_object_is_hidden(
    scene: u64,
    id: u32,
    out_hidden: *mut u32,
) -> BaStatus {
    crate::boundary(|| {
        let out = pointer(out_hidden)?;
        let hidden = if super::is_engine_scene(scene) {
            super::with_engine(scene, |ctx| {
                Ok(u32::from(super::object_ops::is_hidden(ctx, id)?))
            })?
        } else {
            with(&SCENES, scene, |doc| {
                Ok(match decode_fb_object(doc, id)? {
                    FbObject::Mesh(mesh_id) => u32::from(doc.film.hidden.contains(&mesh_id)),
                    FbObject::Light(_) | FbObject::Camera(_) => {
                        u32::from(fallback_hidden_set(doc)?.contains(&id))
                    }
                })
            })?
        };
        unsafe { out.write(hidden) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_object_place_on(scene: u64, id: u32, target_id: u32, gap: f32) -> BaStatus {
    crate::boundary(|| {
        super::check_finite(gap, "gap")?;
        if super::is_engine_scene(scene) {
            return super::with_engine(scene, |ctx| {
                super::object_ops::place_on(ctx, id, target_id, gap)
            });
        }
        with(&SCENES, scene, |doc| {
            fallback_place_on(doc, id, target_id, gap)
        })
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_object_align_to(
    scene: u64,
    id: u32,
    target_id: u32,
    axis_mask: u32,
    mode: u32,
) -> BaStatus {
    crate::boundary(|| {
        if super::is_engine_scene(scene) {
            return super::with_engine(scene, |ctx| {
                super::object_ops::align_to(ctx, id, target_id, axis_mask, mode)
            });
        }
        with(&SCENES, scene, |doc| {
            fallback_align_to(doc, id, target_id, axis_mask, mode)
        })
    })
}

/// # Safety
/// See `include/baku.h`; out_mat_ids/out_len follow the buffer protocol.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_object_material_slots(
    scene: u64,
    id: u32,
    out_mat_ids: *mut u32,
    cap: usize,
    out_len: *mut usize,
) -> BaStatus {
    crate::boundary(|| {
        let ids = if super::is_engine_scene(scene) {
            super::with_engine(scene, |ctx| super::object_ops::material_slots(ctx, id))?
        } else {
            with(&SCENES, scene, |doc| {
                let FbObject::Mesh(mesh_id) = decode_fb_object(doc, id)? else {
                    return Ok(Vec::new());
                };
                let mesh = doc
                    .scene
                    .meshes
                    .get(mesh_id as usize)
                    .ok_or_else(|| invalid("mesh index"))?;
                let mut ids = Vec::new();
                let mut seen = HashSet::new();
                for &mat in &mesh.geometry.material_indices {
                    if mat < 0 || mat as usize >= doc.scene.materials.len() {
                        return Err(invalid("mesh references an unknown material"));
                    }
                    let mat = mat as u32;
                    if seen.insert(mat) {
                        ids.push(mat);
                    }
                }
                Ok(ids)
            })?
        };
        out_u32(&ids, out_mat_ids, cap, out_len)
    })
}

/// # Safety
/// See `include/baku.h`; out_buf/out_len follow the buffer protocol.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_object_modifiers(
    scene: u64,
    id: u32,
    out_buf: *mut u8,
    cap: usize,
    out_len: *mut usize,
) -> BaStatus {
    crate::boundary(|| {
        let names = if super::is_engine_scene(scene) {
            super::with_engine(scene, |ctx| super::object_ops::modifiers(ctx, id))?
        } else {
            with(&SCENES, scene, |doc| {
                let FbObject::Mesh(mesh_id) = decode_fb_object(doc, id)? else {
                    return Ok(Vec::new());
                };
                Ok(doc
                    .film
                    .modifiers
                    .get(&mesh_id)
                    .map(|entries| entries.iter().map(|e| e.name.clone()).collect())
                    .unwrap_or_default())
            })?
        };
        out_names(&names, out_buf, cap, out_len)
    })
}

/// # Safety
/// See `include/baku.h`; out_buf/out_len follow the buffer protocol.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_object_shape_keys(
    scene: u64,
    id: u32,
    out_buf: *mut u8,
    cap: usize,
    out_len: *mut usize,
) -> BaStatus {
    crate::boundary(|| {
        let names = if super::is_engine_scene(scene) {
            super::with_engine(scene, |ctx| super::object_ops::shape_keys(ctx, id))?
        } else {
            with(&SCENES, scene, |doc| {
                let FbObject::Mesh(mesh_id) = decode_fb_object(doc, id)? else {
                    return Ok(Vec::new());
                };
                fallback_shape_key_names(doc, mesh_id)
            })?
        };
        out_names(&names, out_buf, cap, out_len)
    })
}

/// # Safety
/// See `include/baku.h`; out_buf/out_len follow the buffer protocol.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_object_attributes(
    scene: u64,
    id: u32,
    out_buf: *mut u8,
    cap: usize,
    out_len: *mut usize,
) -> BaStatus {
    crate::boundary(|| {
        let names = if super::is_engine_scene(scene) {
            super::with_engine(scene, |ctx| super::object_ops::attributes(ctx, id))?
        } else {
            with(&SCENES, scene, |doc| {
                let FbObject::Mesh(mesh_id) = decode_fb_object(doc, id)? else {
                    return Ok(Vec::new());
                };
                Ok(doc
                    .film
                    .objects
                    .attrs
                    .keys()
                    .filter(|(mesh, _)| *mesh == mesh_id)
                    .map(|(_, name)| name.clone())
                    .collect())
            })?
        };
        out_names(&names, out_buf, cap, out_len)
    })
}

fn fallback_join_meshes(doc: &mut Document, target_id: u32, other_ids: &[u32]) -> Result {
    let FbObject::Mesh(target_mesh) = decode_fb_object(doc, target_id)? else {
        return Err(invalid("target object is not a mesh"));
    };
    let mut seen = HashSet::new();
    seen.insert(target_id);
    for &id in other_ids {
        if !seen.insert(id) {
            return Err(invalid("duplicate or target object in join list"));
        }
        let FbObject::Mesh(_) = decode_fb_object(doc, id)? else {
            return Err(invalid("join source is not a mesh"));
        };
    }
    let target_world = fallback_mesh_world_matrix(doc, target_id)?;
    if target_world.determinant().abs() <= 1e-12 {
        return Err(invalid("target transform is not invertible"));
    }
    let target_inv = target_world.inverse();
    let mut ids = vec![target_id];
    ids.extend_from_slice(other_ids);
    let any_uvs = {
        let mut any = false;
        for &id in &ids {
            let geo = &doc.scene.meshes[id as usize].geometry;
            any |= !geo.uvs.is_empty() && geo.uvs.len() == geo.corner_verts.len();
        }
        any
    };
    let any_materials = {
        let mut any = false;
        for &id in &ids {
            any |= !doc.scene.meshes[id as usize]
                .geometry
                .material_indices
                .is_empty();
        }
        any
    };
    let mut positions = Vec::new();
    let mut face_offsets = vec![0i32];
    let mut corner_verts = Vec::new();
    let mut uvs = Vec::new();
    let mut material_indices = Vec::new();
    for &id in &ids {
        let geometry = doc
            .scene
            .meshes
            .get(id as usize)
            .ok_or_else(|| invalid("mesh index"))?
            .geometry
            .clone();
        let rel = if id == target_id {
            Mat4::IDENTITY
        } else {
            target_inv * fallback_mesh_world_matrix(doc, id)?
        };
        let vertex_offset = i32::try_from(positions.len())
            .map_err(|_| invalid("mesh join vertex count overflow"))?;
        for point in &geometry.positions {
            let transformed = rel.transform_point3(Vec3::from(*point));
            let arr = transformed.to_array();
            super::check_finite3(arr, "joined vertex")?;
            positions.push(arr);
        }
        let flip = rel.determinant() < 0.0;
        let has_uvs = !geometry.uvs.is_empty() && geometry.uvs.len() == geometry.corner_verts.len();
        let nfaces = geometry.face_offsets.len().saturating_sub(1);
        for face in 0..nfaces {
            let start = geometry.face_offsets[face];
            let end = geometry.face_offsets[face + 1];
            if start < 0 || end < start || end as usize > geometry.corner_verts.len() {
                return Err(invalid("invalid mesh face offsets"));
            }
            let start = start as usize;
            let end = end as usize;
            if flip {
                for corner in (start..end).rev() {
                    corner_verts.push(geometry.corner_verts[corner] + vertex_offset);
                    if any_uvs {
                        uvs.push(if has_uvs {
                            geometry.uvs[corner]
                        } else {
                            [0.0, 0.0]
                        });
                    }
                }
            } else {
                for corner in start..end {
                    corner_verts.push(geometry.corner_verts[corner] + vertex_offset);
                    if any_uvs {
                        uvs.push(if has_uvs {
                            geometry.uvs[corner]
                        } else {
                            [0.0, 0.0]
                        });
                    }
                }
            }
            face_offsets.push(
                i32::try_from(corner_verts.len())
                    .map_err(|_| invalid("mesh join corner count overflow"))?,
            );
            if any_materials {
                material_indices.push(geometry.material_indices.get(face).copied().unwrap_or(0));
            }
        }
    }
    let geometry = ba_data_abi::blend::writer::Geometry {
        positions,
        edges: Vec::new(),
        face_offsets,
        corner_verts,
        uvs: if any_uvs { uvs } else { Vec::new() },
        material_indices: if any_materials {
            material_indices
        } else {
            Vec::new()
        },
    };
    doc.scene.meshes[target_mesh as usize].geometry = geometry;
    for &other in other_ids {
        fallback_delete_object(doc, other)?;
    }
    doc.edited = true;
    Ok(())
}

fn fallback_set_modifier_param(
    doc: &mut Document,
    id: u32,
    mod_name: &str,
    param_name: &str,
    value: f32,
) -> Result {
    super::check_finite(value, "modifier parameter")?;
    let FbObject::Mesh(mesh_id) = decode_fb_object(doc, id)? else {
        return Err(invalid("object is not a mesh"));
    };
    let stack = doc
        .film
        .modifiers
        .get_mut(&mesh_id)
        .ok_or_else(|| invalid("unknown modifier"))?;
    let entry = stack
        .iter_mut()
        .find(|entry| entry.name == mod_name)
        .ok_or_else(|| invalid("unknown modifier"))?;
    let checked_count = |value: f32| -> Result<u32> {
        if value < 0.0 || value > u32::MAX as f32 || value.fract() != 0.0 {
            return Err(invalid("modifier parameter expects a non-negative integer"));
        }
        Ok(value as u32)
    };
    let checked_flags = |value: f32| -> Result<u32> {
        if value < 0.0 || value > u32::MAX as f32 {
            return Err(invalid("modifier flags out of range"));
        }
        Ok(value as u32)
    };
    match (entry.kind, param_name) {
        (model::BA_MOD_SUBSURF, "levels" | "level" | "param0" | "render_levels") => {
            entry.count = checked_count(value)?;
            if entry.count == 0 {
                entry.count = 1;
            }
        }
        (model::BA_MOD_BEVEL, "width" | "param0") => entry.param0 = value,
        (model::BA_MOD_BEVEL, "profile" | "param1") => entry.param1 = value,
        (model::BA_MOD_BEVEL, "segments" | "count") => {
            entry.count = checked_count(value)?.max(1);
        }
        (model::BA_MOD_BEVEL, "affect") => {
            if value == 0.0 {
                entry.flags &= !1;
            } else {
                entry.flags |= 1;
            }
        }
        (model::BA_MOD_BEVEL, "flags") => entry.flags = checked_flags(value)?,
        (model::BA_MOD_SOLIDIFY, "thickness" | "param0") => entry.param0 = value,
        (model::BA_MOD_SOLIDIFY, "offset" | "param1") => entry.param1 = value,
        (model::BA_MOD_SOLIDIFY, "rim") => {
            if value != 0.0 {
                entry.flags &= !1;
            } else {
                entry.flags |= 1;
            }
        }
        (model::BA_MOD_SOLIDIFY, "flags") => entry.flags = checked_flags(value)?,
        (model::BA_MOD_DISPLACE, "strength" | "param0") => entry.param0 = value,
        (model::BA_MOD_DISPLACE, "mid_level" | "midlevel" | "param1") => entry.param1 = value,
        (model::BA_MOD_DISPLACE, "depth" | "count") => {
            entry.count = checked_count(value)?.max(1);
        }
        (model::BA_MOD_SHRINKWRAP, "offset" | "param0") => entry.param0 = value,
        (model::BA_MOD_DATA_TRANSFER, "mix_factor" | "param0") => entry.param0 = value,
        (model::BA_MOD_ARMATURE, "flags") => entry.flags = checked_flags(value)?,
        (model::BA_MOD_MASK, "threshold" | "param0") => entry.param0 = value,
        (model::BA_MOD_MASK, "invert" | "flags") => {
            if value != 0.0 {
                entry.flags |= 1;
            } else {
                entry.flags &= !1;
            }
        }
        (model::BA_MOD_MESH_SEQUENCE_CACHE, "flags") => entry.flags = checked_flags(value)?,
        (_, "param0") => entry.param0 = value,
        (_, "param1") => entry.param1 = value,
        (_, "count") => entry.count = checked_count(value)?,
        (_, "flags") => entry.flags = checked_flags(value)?,
        _ => return Err(invalid(&format!("unknown modifier parameter {param_name}"))),
    }
    doc.edited = true;
    Ok(())
}

fn fallback_apply_modifiers(doc: &mut Document, id: u32) -> Result {
    let FbObject::Mesh(mesh_id) = decode_fb_object(doc, id)? else {
        return Err(invalid("object is not a mesh"));
    };
    let Some(entries) = doc.film.modifiers.get(&mesh_id).cloned() else {
        return Ok(());
    };
    if entries.is_empty() {
        doc.film.modifiers.remove(&mesh_id);
        return Ok(());
    }
    let frame = doc.film.frame;
    let modifiers = doc.film.modifiers.clone();
    let mut scene_copy = doc.scene.clone();
    let mut smooth_copy = doc.film.smooth.clone();
    model::evaluate_modifiers(
        &mut scene_copy,
        frame,
        &modifiers,
        &doc.film.objects,
        &mut smooth_copy,
    )?;
    if let Some(mesh) = scene_copy.meshes.get(mesh_id as usize) {
        doc.scene.meshes[mesh_id as usize].geometry = mesh.geometry.clone();
    }
    doc.film.modifiers.remove(&mesh_id);
    if let Some(angle) = smooth_copy.get(&mesh_id).copied() {
        doc.film.smooth.insert(mesh_id, angle);
    }
    doc.edited = true;
    Ok(())
}

fn fallback_material_float(doc: &Document, mat_id: u32, param: u32) -> Result<f32> {
    let shader = doc
        .scene
        .materials
        .get(mat_id as usize)
        .ok_or_else(|| invalid("material index"))?;
    Ok(match param {
        MAT_METALLIC => shader.metallic,
        MAT_ROUGHNESS => shader.roughness,
        MAT_ALPHA => shader.base_color[3],
        MAT_TRANSMISSION => shader.transmission,
        MAT_EMISSION_STRENGTH => shader.emission_strength,
        _ => {
            let slot = mat_param_slot("mat_f", mat_id, param);
            read_f32_sidecar(doc, &slot).unwrap_or(material_default_float(param)?)
        }
    })
}

fn fallback_material_color(doc: &Document, mat_id: u32, param: u32) -> Result<[f32; 4]> {
    let shader = doc
        .scene
        .materials
        .get(mat_id as usize)
        .ok_or_else(|| invalid("material index"))?;
    Ok(match param {
        MAT_BASE_COLOR => shader.base_color,
        MAT_EMISSION_COLOR => {
            let slot = mat_param_slot("mat_c", mat_id, param);
            read_color_sidecar(doc, &slot).unwrap_or([
                shader.emission_color[0],
                shader.emission_color[1],
                shader.emission_color[2],
                1.0,
            ])
        }
        _ => {
            let slot = mat_param_slot("mat_c", mat_id, param);
            read_color_sidecar(doc, &slot).unwrap_or(material_default_color(param)?)
        }
    })
}

/// # Safety
/// See `include/baku.h`; other_ids borrows count object IDs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_mesh_join(
    scene: u64,
    target_id: u32,
    other_ids: *const u32,
    count: usize,
) -> BaStatus {
    crate::boundary(|| {
        let others = unsafe { slice(other_ids, count) }?.to_vec();
        if super::is_engine_scene(scene) {
            return super::with_engine(scene, |ctx| super::mesh_ops::join(ctx, target_id, &others));
        }
        with(&SCENES, scene, |doc| {
            if others.is_empty() {
                let FbObject::Mesh(_) = decode_fb_object(doc, target_id)? else {
                    return Err(invalid("target object is not a mesh"));
                };
                doc.edited = true;
                return Ok(());
            }
            fallback_join_meshes(doc, target_id, &others)
        })
    })
}

/// # Safety
/// See `include/baku.h`; mod_name and param_name are readable C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_mesh_set_modifier_param(
    scene: u64,
    id: u32,
    mod_name: *const c_char,
    param_name: *const c_char,
    value: f32,
) -> BaStatus {
    crate::boundary(|| {
        let mod_name = unsafe { text(mod_name)? };
        let param_name = unsafe { text(param_name)? };
        super::check_finite(value, "modifier parameter")?;
        if super::is_engine_scene(scene) {
            return super::with_engine(scene, |ctx| {
                super::mesh_ops::set_modifier_param(ctx, id, &mod_name, &param_name, value)
            });
        }
        with(&SCENES, scene, |doc| {
            fallback_set_modifier_param(doc, id, &mod_name, &param_name, value)
        })
    })
}

/// # Safety
/// See `include/baku.h`; mod_name is a readable C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_mesh_remove_modifier(
    scene: u64,
    id: u32,
    mod_name: *const c_char,
) -> BaStatus {
    crate::boundary(|| {
        let mod_name = unsafe { text(mod_name)? };
        if super::is_engine_scene(scene) {
            return super::with_engine(scene, |ctx| {
                super::mesh_ops::remove_modifier(ctx, id, &mod_name)
            });
        }
        with(&SCENES, scene, |doc| {
            let FbObject::Mesh(mesh_id) = decode_fb_object(doc, id)? else {
                return Err(invalid("object is not a mesh"));
            };
            let stack = doc
                .film
                .modifiers
                .get_mut(&mesh_id)
                .ok_or_else(|| invalid("unknown modifier"))?;
            let Some(pos) = stack.iter().position(|entry| entry.name == mod_name) else {
                return Err(invalid("unknown modifier"));
            };
            stack.remove(pos);
            doc.edited = true;
            Ok(())
        })
    })
}

/// # Safety
/// See `include/baku.h`; scene and id are handles validated by the engine.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_mesh_apply_modifiers(scene: u64, id: u32) -> BaStatus {
    crate::boundary(|| {
        if super::is_engine_scene(scene) {
            return super::with_engine(scene, |ctx| super::mesh_ops::apply_modifiers(ctx, id));
        }
        with(&SCENES, scene, |doc| fallback_apply_modifiers(doc, id))
    })
}

/// # Safety
/// See `include/baku.h`; key_name is a readable C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_mesh_set_shape_key_name(
    scene: u64,
    id: u32,
    key_name: *const c_char,
    value: f32,
) -> BaStatus {
    crate::boundary(|| {
        let key_name = unsafe { text(key_name)? };
        super::check_finite(value, "shape key value")?;
        if super::is_engine_scene(scene) {
            return super::with_engine(scene, |ctx| {
                super::mesh_ops::set_shape_key_name(ctx, id, &key_name, value)
            });
        }
        let index = with(&SCENES, scene, |doc| {
            let FbObject::Mesh(mesh_id) = decode_fb_object(doc, id)? else {
                return Err(invalid("object is not a mesh"));
            };
            let count = doc.film.objects.shapes.get(&mesh_id).map_or(0, Vec::len);
            if count == 0 {
                return Err(invalid("mesh has no shape keys"));
            }
            let mut names = fallback_shape_key_names(doc, mesh_id)?;
            let idx = if let Some(pos) = names.iter().position(|n| n == &key_name) {
                pos
            } else if (key_name == "Basis" && count > 0) || count == 1 {
                0
            } else if let Some(pos) = (0..count).find(|&i| names[i] == default_shape_key_name(i)) {
                pos
            } else {
                return Err(invalid("unknown shape key name"));
            };
            if names[idx] != key_name {
                names[idx] = key_name;
                fallback_store_shape_key_names(doc, mesh_id, &names)?;
                doc.edited = true;
            }
            Ok(idx as u32)
        })?;
        let status = crate::ba_mesh_set_shape_key(scene, id, index, value);
        if status == BaStatus::Ok {
            Ok(())
        } else {
            Err((status, "shape key update failed".into()))
        }
    })
}

/// # Safety
/// See `include/baku.h`; key_name is a readable C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_mesh_key_shape_key_name(
    scene: u64,
    id: u32,
    key_name: *const c_char,
    frame: u32,
    value: f32,
) -> BaStatus {
    crate::boundary(|| {
        let key_name = unsafe { text(key_name)? };
        super::check_finite(value, "shape key value")?;
        if super::is_engine_scene(scene) {
            return super::with_engine(scene, |ctx| {
                super::mesh_ops::key_shape_key_name(ctx, id, &key_name, frame, value)
            });
        }
        let index = with(&SCENES, scene, |doc| {
            let FbObject::Mesh(mesh_id) = decode_fb_object(doc, id)? else {
                return Err(invalid("object is not a mesh"));
            };
            let count = doc.film.objects.shapes.get(&mesh_id).map_or(0, Vec::len);
            if count == 0 {
                return Err(invalid("mesh has no shape keys"));
            }
            let mut names = fallback_shape_key_names(doc, mesh_id)?;
            let idx = if let Some(pos) = names.iter().position(|n| n == &key_name) {
                pos
            } else if (key_name == "Basis" && count > 0) || count == 1 {
                0
            } else if let Some(pos) = (0..count).find(|&i| names[i] == default_shape_key_name(i)) {
                pos
            } else {
                return Err(invalid("unknown shape key name"));
            };
            if names[idx] != key_name {
                names[idx] = key_name;
                fallback_store_shape_key_names(doc, mesh_id, &names)?;
                doc.edited = true;
            }
            Ok(idx as u32)
        })?;
        let status = crate::ba_mesh_key_shape_key(scene, id, index, frame, value);
        if status == BaStatus::Ok {
            Ok(())
        } else {
            Err((status, "shape key keyframe failed".into()))
        }
    })
}

/// # Safety
/// See `include/baku.h`; out_buf/out_len follow the buffer protocol.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_material_name(
    scene: u64,
    mat_id: u32,
    out_buf: *mut u8,
    cap: usize,
    out_len: *mut usize,
) -> BaStatus {
    crate::boundary(|| {
        let name = if super::is_engine_scene(scene) {
            super::with_engine(scene, |ctx| super::shader_ops::material_name(ctx, mat_id))?
        } else {
            with(&SCENES, scene, |doc| {
                let material = doc
                    .scene
                    .materials
                    .get(mat_id as usize)
                    .ok_or_else(|| invalid("material index"))?;
                Ok(material.name.clone())
            })?
        };
        out_bytes(name.as_bytes(), out_buf, cap, out_len)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_material_set_float(
    scene: u64,
    mat_id: u32,
    param: u32,
    value: f32,
) -> BaStatus {
    crate::boundary(|| {
        material_float_socket(param)?;
        super::check_finite(value, "material parameter")?;
        if super::is_engine_scene(scene) {
            return super::with_engine(scene, |ctx| {
                super::shader_ops::material_set_float(ctx, mat_id, param, value)
            });
        }
        with(&SCENES, scene, |doc| {
            let index = mat_id as usize;
            if index >= doc.scene.materials.len() {
                return Err(invalid("material index"));
            }
            match param {
                MAT_METALLIC => doc.scene.materials[index].metallic = value,
                MAT_ROUGHNESS => doc.scene.materials[index].roughness = value,
                MAT_ALPHA => doc.scene.materials[index].base_color[3] = value,
                MAT_TRANSMISSION => doc.scene.materials[index].transmission = value,
                MAT_EMISSION_STRENGTH => doc.scene.materials[index].emission_strength = value,
                _ => {
                    let slot = mat_param_slot("mat_f", mat_id, param);
                    write_f32_sidecar(doc, &slot, value);
                }
            }
            doc.edited = true;
            Ok(())
        })
    })
}

/// # Safety
/// See `include/baku.h`; out_value points to one writable float.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_material_get_float(
    scene: u64,
    mat_id: u32,
    param: u32,
    out_value: *mut f32,
) -> BaStatus {
    crate::boundary(|| {
        let out = pointer(out_value)?;
        material_float_socket(param)?;
        let value = if super::is_engine_scene(scene) {
            super::with_engine(scene, |ctx| {
                super::shader_ops::material_get_float(ctx, mat_id, param)
            })?
        } else {
            with(&SCENES, scene, |doc| {
                fallback_material_float(doc, mat_id, param)
            })?
        };
        unsafe { out.write(value) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_material_set_color(
    scene: u64,
    mat_id: u32,
    param: u32,
    r: f32,
    g: f32,
    b: f32,
    a: f32,
) -> BaStatus {
    crate::boundary(|| {
        material_color_socket(param)?;
        super::check_finite3([r, g, b], "material color")?;
        super::check_finite(a, "material alpha")?;
        if super::is_engine_scene(scene) {
            return super::with_engine(scene, |ctx| {
                super::shader_ops::material_set_color(ctx, mat_id, param, [r, g, b, a])
            });
        }
        with(&SCENES, scene, |doc| {
            let index = mat_id as usize;
            if index >= doc.scene.materials.len() {
                return Err(invalid("material index"));
            }
            match param {
                MAT_BASE_COLOR => {
                    doc.scene.materials[index].base_color = [r, g, b, a];
                }
                MAT_EMISSION_COLOR => {
                    doc.scene.materials[index].emission_color = [r, g, b];
                    let slot = mat_param_slot("mat_c", mat_id, param);
                    write_color_sidecar(doc, &slot, [r, g, b, a]);
                }
                _ => {
                    let slot = mat_param_slot("mat_c", mat_id, param);
                    write_color_sidecar(doc, &slot, [r, g, b, a]);
                }
            }
            doc.edited = true;
            Ok(())
        })
    })
}

/// # Safety
/// See `include/baku.h`; out_rgba points to four writable floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_material_get_color(
    scene: u64,
    mat_id: u32,
    param: u32,
    out_rgba: *mut f32,
) -> BaStatus {
    crate::boundary(|| {
        material_color_socket(param)?;
        let value = if super::is_engine_scene(scene) {
            super::with_engine(scene, |ctx| {
                super::shader_ops::material_get_color(ctx, mat_id, param)
            })?
        } else {
            with(&SCENES, scene, |doc| {
                fallback_material_color(doc, mat_id, param)
            })?
        };
        write_mat4_f32(out_rgba, value)
    })
}

/// # Safety
/// See `include/baku.h`; name is readable and out_id is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_light_find(
    scene: u64,
    name: *const c_char,
    out_id: *mut u32,
) -> BaStatus {
    crate::boundary(|| {
        let out = pointer(out_id)?;
        let name = unsafe { text(name)? };
        let id = if super::is_engine_scene(scene) {
            super::with_engine(scene, |ctx| super::light_cam::light_find(ctx, &name))?
        } else {
            with(&SCENES, scene, |doc| {
                let names = fallback_light_names(doc)?;
                let deleted = fallback_deleted(doc)?;
                for (index, light_name) in names.iter().enumerate() {
                    let id = index as u32;
                    if light_name == &name && !deleted.contains(&encode_light_object(id)) {
                        return Ok(id);
                    }
                }
                Err(invalid("unknown light name"))
            })?
        };
        unsafe { out.write(id) };
        Ok(())
    })
}

/// # Safety
/// See `include/baku.h`; out_buf/out_len follow the buffer protocol.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_light_name(
    scene: u64,
    id: u32,
    out_buf: *mut u8,
    cap: usize,
    out_len: *mut usize,
) -> BaStatus {
    crate::boundary(|| {
        let name = if super::is_engine_scene(scene) {
            super::with_engine(scene, |ctx| super::light_cam::light_name(ctx, id))?
        } else {
            with(&SCENES, scene, |doc| {
                let deleted = fallback_deleted(doc)?;
                if deleted.contains(&encode_light_object(id)) {
                    return Err(invalid("light was deleted"));
                }
                fallback_light_name(doc, id)
            })?
        };
        out_bytes(name.as_bytes(), out_buf, cap, out_len)
    })
}

/// # Safety
/// See `include/baku.h`; out_obj_id points to one writable u32.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_light_as_object(scene: u64, id: u32, out_obj_id: *mut u32) -> BaStatus {
    crate::boundary(|| {
        let out = pointer(out_obj_id)?;
        let obj_id = if super::is_engine_scene(scene) {
            super::with_engine(scene, |ctx| super::light_cam::light_as_object(ctx, id))?
        } else {
            with(&SCENES, scene, |doc| {
                let deleted = fallback_deleted(doc)?;
                if (id as usize) >= doc.film.lights.len()
                    || deleted.contains(&encode_light_object(id))
                {
                    return Err(invalid("light id out of range"));
                }
                Ok(encode_light_object(id))
            })?
        };
        unsafe { out.write(obj_id) };
        Ok(())
    })
}

/// # Safety
/// See `include/baku.h`; out_xyz points to three writable floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_light_get_pos(scene: u64, id: u32, out_xyz: *mut f32) -> BaStatus {
    crate::boundary(|| {
        let position = if super::is_engine_scene(scene) {
            super::with_engine(scene, |ctx| super::light_cam::light_get_pos(ctx, id))?
        } else {
            with(&SCENES, scene, |doc| {
                let deleted = fallback_deleted(doc)?;
                if deleted.contains(&encode_light_object(id)) {
                    return Err(invalid("light was deleted"));
                }
                let (pose, _) = doc
                    .film
                    .lights
                    .get(id as usize)
                    .ok_or_else(|| invalid("light id out of range"))?;
                Ok(pose.location)
            })?
        };
        write_vec3(out_xyz, position)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_light_set_pos(scene: u64, id: u32, x: f32, y: f32, z: f32) -> BaStatus {
    crate::boundary(|| {
        let position = [x, y, z];
        super::check_finite3(position, "light position")?;
        if super::is_engine_scene(scene) {
            return super::with_engine(scene, |ctx| {
                super::light_cam::light_set_pos(ctx, id, x, y, z)
            });
        }
        with(&SCENES, scene, |doc| {
            let deleted = fallback_deleted(doc)?;
            if deleted.contains(&encode_light_object(id)) {
                return Err(invalid("light was deleted"));
            }
            let idx = id as usize;
            let pose = &mut doc
                .film
                .lights
                .get_mut(idx)
                .ok_or_else(|| invalid("light id out of range"))?
                .0;
            pose.location = position;
            if idx == 0 {
                doc.scene.light.location = position;
            }
            doc.edited = true;
            Ok(())
        })
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_light_look_at(scene: u64, id: u32, tx: f32, ty: f32, tz: f32) -> BaStatus {
    crate::boundary(|| {
        let target = [tx, ty, tz];
        super::check_finite3(target, "light target")?;
        if super::is_engine_scene(scene) {
            return super::with_engine(scene, |ctx| {
                super::light_cam::light_look_at(ctx, id, tx, ty, tz)
            });
        }
        with(&SCENES, scene, |doc| {
            let deleted = fallback_deleted(doc)?;
            if deleted.contains(&encode_light_object(id)) {
                return Err(invalid("light was deleted"));
            }
            let idx = id as usize;
            let current = doc
                .film
                .lights
                .get(idx)
                .ok_or_else(|| invalid("light id out of range"))?
                .0
                .location;
            let pose = film::aim(current, target)?;
            doc.film.lights[idx].0 = pose.clone();
            if idx == 0 {
                doc.scene.light = pose;
            }
            doc.edited = true;
            Ok(())
        })
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_light_set_energy(scene: u64, id: u32, watts: f32) -> BaStatus {
    crate::boundary(|| {
        super::check_finite(watts, "light energy")?;
        if watts < 0.0 {
            return Err(invalid("light energy must be non-negative"));
        }
        if super::is_engine_scene(scene) {
            return super::with_engine(scene, |ctx| {
                super::light_cam::light_set_energy(ctx, id, watts)
            });
        }
        with(&SCENES, scene, |doc| {
            let deleted = fallback_deleted(doc)?;
            if deleted.contains(&encode_light_object(id)) {
                return Err(invalid("light was deleted"));
            }
            let idx = id as usize;
            let lamp = &mut doc
                .film
                .lights
                .get_mut(idx)
                .ok_or_else(|| invalid("light id out of range"))?
                .1;
            lamp.energy = watts;
            if idx == 0 {
                doc.scene.energy = watts;
            }
            doc.edited = true;
            Ok(())
        })
    })
}

/// # Safety
/// See `include/baku.h`; out_watts points to one writable float.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_light_get_energy(scene: u64, id: u32, out_watts: *mut f32) -> BaStatus {
    crate::boundary(|| {
        let out = pointer(out_watts)?;
        let energy = if super::is_engine_scene(scene) {
            super::with_engine(scene, |ctx| super::light_cam::light_get_energy(ctx, id))?
        } else {
            with(&SCENES, scene, |doc| {
                let deleted = fallback_deleted(doc)?;
                if deleted.contains(&encode_light_object(id)) {
                    return Err(invalid("light was deleted"));
                }
                Ok(doc
                    .film
                    .lights
                    .get(id as usize)
                    .ok_or_else(|| invalid("light id out of range"))?
                    .1
                    .energy)
            })?
        };
        unsafe { out.write(energy) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_light_set_color(scene: u64, id: u32, r: f32, g: f32, b: f32) -> BaStatus {
    crate::boundary(|| {
        let color = [r, g, b];
        super::check_finite3(color, "light color")?;
        if !nonnegative(color) {
            return Err(invalid("light color must be non-negative"));
        }
        if super::is_engine_scene(scene) {
            return super::with_engine(scene, |ctx| {
                super::light_cam::light_set_color(ctx, id, r, g, b)
            });
        }
        with(&SCENES, scene, |doc| {
            let deleted = fallback_deleted(doc)?;
            if deleted.contains(&encode_light_object(id)) {
                return Err(invalid("light was deleted"));
            }
            let idx = id as usize;
            let lamp = &mut doc
                .film
                .lights
                .get_mut(idx)
                .ok_or_else(|| invalid("light id out of range"))?
                .1;
            lamp.rgb = color;
            if idx == 0 {
                doc.scene.light_color = color;
            }
            doc.edited = true;
            Ok(())
        })
    })
}

/// # Safety
/// See `include/baku.h`; out_rgb points to three writable floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_light_get_color(scene: u64, id: u32, out_rgb: *mut f32) -> BaStatus {
    crate::boundary(|| {
        let color = if super::is_engine_scene(scene) {
            super::with_engine(scene, |ctx| super::light_cam::light_get_color(ctx, id))?
        } else {
            with(&SCENES, scene, |doc| {
                let deleted = fallback_deleted(doc)?;
                if deleted.contains(&encode_light_object(id)) {
                    return Err(invalid("light was deleted"));
                }
                Ok(doc
                    .film
                    .lights
                    .get(id as usize)
                    .ok_or_else(|| invalid("light id out of range"))?
                    .1
                    .rgb)
            })?
        };
        write_vec3(out_rgb, color)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_light_set_temperature(scene: u64, id: u32, kelvin: f32) -> BaStatus {
    crate::boundary(|| {
        super::check_finite(kelvin, "light temperature")?;
        if kelvin <= 0.0 {
            return Err(invalid("invalid light temperature"));
        }
        if super::is_engine_scene(scene) {
            return super::with_engine(scene, |ctx| {
                super::light_cam::light_set_temperature(ctx, id, kelvin)
            });
        }
        with(&SCENES, scene, |doc| {
            let deleted = fallback_deleted(doc)?;
            if deleted.contains(&encode_light_object(id)) {
                return Err(invalid("light was deleted"));
            }
            let lamp = &mut doc
                .film
                .lights
                .get_mut(id as usize)
                .ok_or_else(|| invalid("light id out of range"))?
                .1;
            lamp.kelvin = kelvin;
            let frame = doc.film.frame;
            doc.film
                .light_tracks
                .entry(id)
                .or_default()
                .temperature
                .insert(frame, kelvin);
            doc.edited = true;
            Ok(())
        })
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_light_set_shadow(scene: u64, id: u32, enabled: u32) -> BaStatus {
    crate::boundary(|| {
        let enabled = enabled != 0;
        if super::is_engine_scene(scene) {
            return super::with_engine(scene, |ctx| {
                super::light_cam::light_set_shadow(ctx, id, enabled)
            });
        }
        with(&SCENES, scene, |doc| {
            let deleted = fallback_deleted(doc)?;
            if deleted.contains(&encode_light_object(id)) {
                return Err(invalid("light was deleted"));
            }
            if (id as usize) >= doc.film.lights.len() {
                return Err(invalid("light id out of range"));
            }
            set_meta_bytes(doc, format!("light_shadow:{id}"), vec![u8::from(enabled)]);
            doc.edited = true;
            Ok(())
        })
    })
}

/// # Safety
/// See `include/baku.h`; name is readable and out_id is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_camera_find(
    scene: u64,
    name: *const c_char,
    out_id: *mut u32,
) -> BaStatus {
    crate::boundary(|| {
        let out = pointer(out_id)?;
        let name = unsafe { text(name)? };
        let id = if super::is_engine_scene(scene) {
            super::with_engine(scene, |ctx| super::light_cam::camera_find(ctx, &name))?
        } else {
            with(&SCENES, scene, |doc| {
                let cams = fallback_loaded_cameras(doc)?;
                let deleted = fallback_deleted(doc)?;
                for (index, camera) in cams.list.iter().enumerate() {
                    let id = index as u32;
                    if camera.name == name && !deleted.contains(&encode_camera_object(id)) {
                        return Ok(id);
                    }
                }
                Err(invalid("unknown camera name"))
            })?
        };
        unsafe { out.write(id) };
        Ok(())
    })
}

/// # Safety
/// See `include/baku.h`; out_id points to one writable u32.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_camera_active(scene: u64, out_id: *mut u32) -> BaStatus {
    crate::boundary(|| {
        let out = pointer(out_id)?;
        let id = if super::is_engine_scene(scene) {
            super::with_engine(scene, super::light_cam::camera_active)?
        } else {
            with(&SCENES, scene, |doc| {
                let cams = fallback_loaded_cameras(doc)?;
                let deleted = fallback_deleted(doc)?;
                if (cams.active as usize) < cams.list.len()
                    && !deleted.contains(&encode_camera_object(cams.active))
                {
                    Ok(cams.active)
                } else {
                    Ok(u32::MAX)
                }
            })?
        };
        unsafe { out.write(id) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_camera_set_active(scene: u64, id: u32) -> BaStatus {
    crate::boundary(|| {
        if super::is_engine_scene(scene) {
            return super::with_engine(scene, |ctx| super::light_cam::camera_set_active(ctx, id));
        }
        with(&SCENES, scene, |doc| {
            if id == u32::MAX {
                let mut cams = fallback_loaded_cameras(doc)?;
                cams.active = u32::MAX;
                fallback_store_cameras(doc, &cams)?;
                doc.edited = true;
                return Ok(());
            }
            let deleted = fallback_deleted(doc)?;
            if deleted.contains(&encode_camera_object(id)) {
                return Err(invalid("camera was deleted"));
            }
            let mut cams = fallback_loaded_cameras(doc)?;
            if (id as usize) >= cams.list.len() {
                return Err(invalid("camera id out of range"));
            }
            cams.active = id;
            fallback_sync_active_camera(doc, &cams)?;
            fallback_store_cameras(doc, &cams)?;
            doc.edited = true;
            Ok(())
        })
    })
}

/// # Safety
/// See `include/baku.h`; name is readable and cam/out_id are readable/writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_camera_add(
    scene: u64,
    name: *const c_char,
    cam: *const BaCamera,
    out_id: *mut u32,
) -> BaStatus {
    crate::boundary(|| {
        let out = pointer(out_id)?;
        let name = unsafe { text(name)? };
        let cam = unsafe { pointer(cam.cast_mut())?.read() };
        crate::motion::interval(cam.shutter, cam.shutter_open, cam.shutter_close)?;
        if cam.continuous > 1
            || !nonnegative([cam.lens_mm, cam.focus_m, cam.fstop])
            || cam.lens_mm == 0.0
            || (cam.focus_m == 0.0) != (cam.fstop == 0.0)
            || !cam.eye.into_iter().chain(cam.target).all(f32::is_finite)
        {
            return Err(invalid("invalid camera parameters"));
        }
        let pose = film::aim(cam.eye, cam.target)?;
        let id = if super::is_engine_scene(scene) {
            super::with_engine(scene, |ctx| super::light_cam::camera_add(ctx, &name, &cam))?
        } else {
            with(&SCENES, scene, |doc| {
                let mut cams = fallback_loaded_cameras(doc)?;
                let unique = fallback_unique_object_name(doc, &name)?;
                let id =
                    u32::try_from(cams.list.len()).map_err(|_| invalid("camera count overflow"))?;
                cams.list.push(FallbackCamera {
                    name: unique,
                    location: pose.location,
                    rotation: pose.rotation,
                    scale: pose.scale,
                    lens_mm: cam.lens_mm,
                    focus_m: cam.focus_m,
                    fstop: cam.fstop,
                    shift_x: 0.0,
                    shift_y: 0.0,
                });
                if cams.active == u32::MAX {
                    cams.active = id;
                }
                if cams.active == id {
                    fallback_sync_active_camera(doc, &cams)?;
                }
                fallback_store_cameras(doc, &cams)?;
                doc.edited = true;
                Ok(id)
            })?
        };
        unsafe { out.write(id) };
        Ok(())
    })
}

/// # Safety
/// See `include/baku.h`; out_buf/out_len follow the buffer protocol.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_camera_name(
    scene: u64,
    id: u32,
    out_buf: *mut u8,
    cap: usize,
    out_len: *mut usize,
) -> BaStatus {
    crate::boundary(|| {
        let name = if super::is_engine_scene(scene) {
            super::with_engine(scene, |ctx| super::light_cam::camera_name(ctx, id))?
        } else {
            with(&SCENES, scene, |doc| {
                let deleted = fallback_deleted(doc)?;
                if deleted.contains(&encode_camera_object(id)) {
                    return Err(invalid("camera was deleted"));
                }
                let cams = fallback_loaded_cameras(doc)?;
                Ok(cams
                    .list
                    .get(id as usize)
                    .ok_or_else(|| invalid("camera id out of range"))?
                    .name
                    .clone())
            })?
        };
        out_bytes(name.as_bytes(), out_buf, cap, out_len)
    })
}

/// # Safety
/// See `include/baku.h`; out_obj_id points to one writable u32.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_camera_as_object(
    scene: u64,
    id: u32,
    out_obj_id: *mut u32,
) -> BaStatus {
    crate::boundary(|| {
        let out = pointer(out_obj_id)?;
        let obj_id = if super::is_engine_scene(scene) {
            super::with_engine(scene, |ctx| super::light_cam::camera_as_object(ctx, id))?
        } else {
            with(&SCENES, scene, |doc| {
                let deleted = fallback_deleted(doc)?;
                if deleted.contains(&encode_camera_object(id)) {
                    return Err(invalid("camera was deleted"));
                }
                let cams = fallback_loaded_cameras(doc)?;
                if (id as usize) >= cams.list.len() {
                    return Err(invalid("camera id out of range"));
                }
                Ok(encode_camera_object(id))
            })?
        };
        unsafe { out.write(obj_id) };
        Ok(())
    })
}

/// # Safety
/// See `include/baku.h`; out_xyz points to three writable floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_camera_get_pos(scene: u64, id: u32, out_xyz: *mut f32) -> BaStatus {
    crate::boundary(|| {
        let position = if super::is_engine_scene(scene) {
            super::with_engine(scene, |ctx| super::light_cam::camera_get_pos(ctx, id))?
        } else {
            with(&SCENES, scene, |doc| {
                let deleted = fallback_deleted(doc)?;
                if deleted.contains(&encode_camera_object(id)) {
                    return Err(invalid("camera was deleted"));
                }
                let cams = fallback_loaded_cameras(doc)?;
                Ok(cams
                    .list
                    .get(id as usize)
                    .ok_or_else(|| invalid("camera id out of range"))?
                    .location)
            })?
        };
        write_vec3(out_xyz, position)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_camera_set_pos(scene: u64, id: u32, x: f32, y: f32, z: f32) -> BaStatus {
    crate::boundary(|| {
        let position = [x, y, z];
        super::check_finite3(position, "camera position")?;
        if super::is_engine_scene(scene) {
            return super::with_engine(scene, |ctx| {
                super::light_cam::camera_set_pos(ctx, id, x, y, z)
            });
        }
        with(&SCENES, scene, |doc| {
            let deleted = fallback_deleted(doc)?;
            if deleted.contains(&encode_camera_object(id)) {
                return Err(invalid("camera was deleted"));
            }
            let mut cams = fallback_loaded_cameras(doc)?;
            let cam = cams
                .list
                .get_mut(id as usize)
                .ok_or_else(|| invalid("camera id out of range"))?;
            cam.location = position;
            if cams.active == id {
                fallback_sync_active_camera(doc, &cams)?;
            }
            fallback_store_cameras(doc, &cams)?;
            doc.edited = true;
            Ok(())
        })
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_camera_look_at(scene: u64, id: u32, tx: f32, ty: f32, tz: f32) -> BaStatus {
    crate::boundary(|| {
        let target = [tx, ty, tz];
        super::check_finite3(target, "camera target")?;
        if super::is_engine_scene(scene) {
            return super::with_engine(scene, |ctx| {
                super::light_cam::camera_look_at(ctx, id, tx, ty, tz)
            });
        }
        with(&SCENES, scene, |doc| {
            let deleted = fallback_deleted(doc)?;
            if deleted.contains(&encode_camera_object(id)) {
                return Err(invalid("camera was deleted"));
            }
            let mut cams = fallback_loaded_cameras(doc)?;
            let cam = cams
                .list
                .get_mut(id as usize)
                .ok_or_else(|| invalid("camera id out of range"))?;
            let pose = film::aim(cam.location, target)?;
            cam.rotation = pose.rotation;
            if cams.active == id {
                fallback_sync_active_camera(doc, &cams)?;
            }
            fallback_store_cameras(doc, &cams)?;
            doc.edited = true;
            Ok(())
        })
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_camera_set_lens(scene: u64, id: u32, lens_mm: f32) -> BaStatus {
    crate::boundary(|| {
        super::check_finite(lens_mm, "camera lens")?;
        if lens_mm <= 0.0 {
            return Err(invalid("camera lens must be positive"));
        }
        if super::is_engine_scene(scene) {
            return super::with_engine(scene, |ctx| {
                super::light_cam::camera_set_lens(ctx, id, lens_mm)
            });
        }
        with(&SCENES, scene, |doc| {
            let deleted = fallback_deleted(doc)?;
            if deleted.contains(&encode_camera_object(id)) {
                return Err(invalid("camera was deleted"));
            }
            let mut cams = fallback_loaded_cameras(doc)?;
            let cam = cams
                .list
                .get_mut(id as usize)
                .ok_or_else(|| invalid("camera id out of range"))?;
            cam.lens_mm = lens_mm;
            if cams.active == id {
                fallback_sync_active_camera(doc, &cams)?;
            }
            fallback_store_cameras(doc, &cams)?;
            doc.edited = true;
            Ok(())
        })
    })
}

/// # Safety
/// See `include/baku.h`; out_lens_mm points to one writable float.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_camera_get_lens(
    scene: u64,
    id: u32,
    out_lens_mm: *mut f32,
) -> BaStatus {
    crate::boundary(|| {
        let out = pointer(out_lens_mm)?;
        let lens = if super::is_engine_scene(scene) {
            super::with_engine(scene, |ctx| super::light_cam::camera_get_lens(ctx, id))?
        } else {
            with(&SCENES, scene, |doc| {
                let deleted = fallback_deleted(doc)?;
                if deleted.contains(&encode_camera_object(id)) {
                    return Err(invalid("camera was deleted"));
                }
                let cams = fallback_loaded_cameras(doc)?;
                Ok(cams
                    .list
                    .get(id as usize)
                    .ok_or_else(|| invalid("camera id out of range"))?
                    .lens_mm)
            })?
        };
        unsafe { out.write(lens) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_camera_set_dof(scene: u64, id: u32, focus_m: f32, fstop: f32) -> BaStatus {
    crate::boundary(|| {
        super::check_finite(focus_m, "focus distance")?;
        super::check_finite(fstop, "fstop")?;
        if focus_m < 0.0 || fstop < 0.0 || (focus_m == 0.0) != (fstop == 0.0) {
            return Err(invalid("invalid camera DOF"));
        }
        if super::is_engine_scene(scene) {
            return super::with_engine(scene, |ctx| {
                super::light_cam::camera_set_dof(ctx, id, focus_m, fstop)
            });
        }
        with(&SCENES, scene, |doc| {
            let deleted = fallback_deleted(doc)?;
            if deleted.contains(&encode_camera_object(id)) {
                return Err(invalid("camera was deleted"));
            }
            let mut cams = fallback_loaded_cameras(doc)?;
            let cam = cams
                .list
                .get_mut(id as usize)
                .ok_or_else(|| invalid("camera id out of range"))?;
            cam.focus_m = focus_m;
            cam.fstop = fstop;
            if cams.active == id {
                fallback_sync_active_camera(doc, &cams)?;
            }
            fallback_store_cameras(doc, &cams)?;
            doc.edited = true;
            Ok(())
        })
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_camera_set_shift(scene: u64, id: u32, shift_x: f32, shift_y: f32) -> BaStatus {
    crate::boundary(|| {
        super::check_finite(shift_x, "shift_x")?;
        super::check_finite(shift_y, "shift_y")?;
        if super::is_engine_scene(scene) {
            return super::with_engine(scene, |ctx| {
                super::light_cam::camera_set_shift(ctx, id, shift_x, shift_y)
            });
        }
        with(&SCENES, scene, |doc| {
            let deleted = fallback_deleted(doc)?;
            if deleted.contains(&encode_camera_object(id)) {
                return Err(invalid("camera was deleted"));
            }
            let mut cams = fallback_loaded_cameras(doc)?;
            let cam = cams
                .list
                .get_mut(id as usize)
                .ok_or_else(|| invalid("camera id out of range"))?;
            cam.shift_x = shift_x;
            cam.shift_y = shift_y;
            if cams.active == id {
                fallback_sync_active_camera(doc, &cams)?;
            }
            fallback_store_cameras(doc, &cams)?;
            doc.edited = true;
            Ok(())
        })
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_camera_frame_object(
    scene: u64,
    cam_id: u32,
    obj_id: u32,
    margin: f32,
) -> BaStatus {
    crate::boundary(|| {
        super::check_finite(margin, "margin")?;
        if margin <= 0.0 {
            return Err(invalid("invalid camera frame margin"));
        }
        if super::is_engine_scene(scene) {
            return super::with_engine(scene, |ctx| {
                super::light_cam::camera_frame_object(ctx, cam_id, obj_id, margin)
            });
        }
        with(&SCENES, scene, |doc| {
            let deleted = fallback_deleted(doc)?;
            if deleted.contains(&encode_camera_object(cam_id)) {
                return Err(invalid("camera was deleted"));
            }
            let FbObject::Mesh(_) = decode_fb_object(doc, obj_id)? else {
                return Err(invalid("target object has no bounds"));
            };
            let bounds = fallback_bounds(doc, obj_id, true)?;
            let center = [
                (bounds.min[0] + bounds.max[0]) * 0.5,
                (bounds.min[1] + bounds.max[1]) * 0.5,
                (bounds.min[2] + bounds.max[2]) * 0.5,
            ];
            let diagonal = Vec3::from(bounds.max) - Vec3::from(bounds.min);
            let radius = diagonal.length() * 0.5;
            if !(radius.is_finite() && radius > 0.0) {
                return Err(invalid("object has zero bounds"));
            }
            let mut cams = fallback_loaded_cameras(doc)?;
            let cam = cams
                .list
                .get_mut(cam_id as usize)
                .ok_or_else(|| invalid("camera id out of range"))?;
            let lens = cam.lens_mm;
            if !(lens.is_finite() && lens > 0.0) {
                return Err(invalid("camera lens must be positive"));
            }
            let sensor = 36.0_f32;
            let half_fov = (sensor * 0.5 / lens).atan();
            let sin_half = half_fov.sin();
            if !(sin_half.is_finite() && sin_half > 0.0) {
                return Err(invalid("camera field of view is invalid"));
            }
            let center_vec = Vec3::from(center);
            let mut direction = (Vec3::from(cam.location) - center_vec).normalize_or_zero();
            if direction.length_squared() < 1e-12 {
                direction = Vec3::Z;
            }
            let distance = radius / sin_half * (1.0 + margin);
            if !(distance.is_finite() && distance > 0.0) {
                return Err(invalid("invalid framing distance"));
            }
            let new_eye = center_vec + direction * distance;
            let pose = film::aim(new_eye.to_array(), center)?;
            cam.location = pose.location;
            cam.rotation = pose.rotation;
            if cams.active == cam_id {
                fallback_sync_active_camera(doc, &cams)?;
            }
            fallback_store_cameras(doc, &cams)?;
            doc.edited = true;
            Ok(())
        })
    })
}
