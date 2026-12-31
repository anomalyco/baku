//! In-process `BaHostApi` vtable and live `NativeEngine`-synchronized `BaScene` host.
//!
//! Hot-loaded `.blood` shared libraries receive `(&BA_HOST_API, live_scene.handle())`
//! in `ba_blood_entry`, executing directly against the warm daemon's in-memory scene
//! with O(1) atomic checkpoint/rollback and zero-spawn warm Cycles rendering.

use super::*;
use ba_blend::{
    scene::{LightType, ObjectType},
    writer::{MeshObject, Shader},
};
use ba_core::dom::{Handle, Kind, NativeEngine, Result as DomResult, mesh::MeshGeometry};
use glam::{Mat4, Vec3};
use serde_json::{Value as JsonValue, json};
use std::{
    cell::Cell,
    collections::{HashMap, HashSet},
    ffi::{CStr, CString, c_char, c_void},
    path::{Path, PathBuf},
    ptr,
    sync::Arc,
};

pub const BA_HOST_ABI_VERSION: u32 = 3;

/// Canonical Blender IDProperty key for a generic `ba-ext` v2 binary state slot.
/// Fits Blender's 63-byte IDProperty name limit with collision-free BLAKE3 fallback.
pub fn ext_state_idprop_key(slot_id: &str) -> String {
    let direct = format!("ba_ext:{slot_id}");
    if direct.len() <= 63 {
        direct
    } else {
        let h = blake3::hash(slot_id.as_bytes()).to_hex();
        format!("ba_ext_h:{}", &h[..40])
    }
}

pub type BaBloodEntryFn = unsafe extern "C" fn(*const BaHostApi, u64) -> i32;

type SceneGarments = unsafe extern "C" fn(
    u64,
    *const BaGarmentConfig,
    *const BaGarment,
    usize,
    *const BaGarmentMaterial,
    usize,
    *const BaGarmentZone,
    usize,
    *const BaGarmentSeam,
    usize,
    *const BaGarmentCrease,
    usize,
    *const BaGarmentChamber,
    usize,
    *const BaGarmentBody,
    usize,
    *const BaGarmentWind,
    *const f32,
    usize,
    *const u32,
    usize,
    *const c_char,
    *const c_char,
    *mut u32,
) -> BaStatus;

type SceneGarmentsEx = unsafe extern "C" fn(
    u64,
    *const BaGarmentConfig,
    *const BaGarment,
    usize,
    *const BaGarmentMaterial,
    usize,
    *const BaGarmentZone,
    usize,
    *const BaGarmentSeam,
    usize,
    *const BaGarmentCrease,
    usize,
    *const BaGarmentChamber,
    usize,
    *const BaGarmentBody,
    usize,
    *const BaGarmentAttachment,
    usize,
    *const BaGarmentTie,
    usize,
    *const BaGarmentCollisionPair,
    usize,
    *const BaGarmentWind,
    *const f32,
    usize,
    *const u32,
    usize,
    *const c_char,
    *const c_char,
    *mut u32,
) -> BaStatus;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct BaHostApi {
    pub abi_version: u32,
    pub struct_size: u32,
    pub last_error: extern "C" fn() -> *const c_char,
    pub scene_new: unsafe extern "C" fn(*mut u64) -> BaStatus,
    pub scene_open_blend: unsafe extern "C" fn(*const c_char, *mut u64) -> BaStatus,
    pub scene_save_blend: unsafe extern "C" fn(u64, *const c_char) -> BaStatus,
    pub scene_free: unsafe extern "C" fn(u64) -> BaStatus,
    pub scene_add_mesh: unsafe extern "C" fn(
        u64,
        *const c_char,
        *const f32,
        usize,
        *const u32,
        usize,
        *mut u32,
    ) -> BaStatus,
    pub scene_set_transform: unsafe extern "C" fn(u64, u32, *const f32) -> BaStatus,
    pub scene_export_bsg1:
        unsafe extern "C" fn(u64, *const c_char, *const c_char, u32, u32, u32) -> BaStatus,
    pub geonodes_eval: unsafe extern "C" fn(u64, u32, *const f32, u32) -> BaStatus,
    pub anim_eval_frame: unsafe extern "C" fn(u64, *const c_char, f32) -> BaStatus,
    pub scene_primitive:
        unsafe extern "C" fn(u64, *const c_char, u32, f32, f32, f32, u32, *mut u32) -> BaStatus,
    pub scene_rounded_box:
        unsafe extern "C" fn(u64, *const c_char, f32, f32, f32, f32, u32, *mut u32) -> BaStatus,
    pub scene_shading: extern "C" fn(u64, u32, f32) -> BaStatus,
    pub scene_profile: unsafe extern "C" fn(
        u64,
        *const c_char,
        *const f32,
        usize,
        *const f32,
        usize,
        u32,
        u32,
        *mut u32,
    ) -> BaStatus,
    pub scene_modify: unsafe extern "C" fn(u64, u32, *const c_char, f32, f32, u32) -> BaStatus,
    pub scene_boolean: unsafe extern "C" fn(u64, u32, u32, *const c_char) -> BaStatus,
    pub scene_clearance: unsafe extern "C" fn(u64, u32, u32, *mut f32) -> BaStatus,
    pub scene_lint: extern "C" fn(u64) -> BaStatus,
    pub scene_blank: unsafe extern "C" fn(*const c_char, *mut u32) -> BaStatus,
    pub scene_import: unsafe extern "C" fn(u64, *const c_char, u32, *mut u32) -> BaStatus,
    pub scene_part: unsafe extern "C" fn(u64, u32, *const c_char, *mut u32) -> BaStatus,
    pub scene_asset_pose:
        unsafe extern "C" fn(u64, u32, u32, *const c_char, f32, f32, f32) -> BaStatus,
    pub scene_motion: unsafe extern "C" fn(u64, u32, *const c_char, u32) -> BaStatus,
    pub scene_uv: unsafe extern "C" fn(u64, u32, *const f32, usize) -> BaStatus,
    pub scene_pose: extern "C" fn(u64, u32, u32, u32, f32, f32, f32) -> BaStatus,
    pub scene_parent: extern "C" fn(u64, u32, u32) -> BaStatus,
    pub scene_material:
        unsafe extern "C" fn(u64, *const c_char, *const BaMaterial, *mut u32) -> BaStatus,
    pub scene_assign: extern "C" fn(u64, u32, u32) -> BaStatus,
    pub scene_texture: unsafe extern "C" fn(u64, u32, *const c_char) -> BaStatus,
    pub scene_pbr: unsafe extern "C" fn(u64, *const c_char, *const BaPbr, *mut u32) -> BaStatus,
    pub scene_map: unsafe extern "C" fn(u64, u32, u32, *const c_char, f32) -> BaStatus,
    pub scene_uv_scale: extern "C" fn(u64, u32, f32, f32) -> BaStatus,
    pub shader_node_add: unsafe extern "C" fn(u64, u32, *const c_char, *mut u32) -> BaStatus,
    pub shader_set_float: unsafe extern "C" fn(u64, u32, u32, *const c_char, f32) -> BaStatus,
    pub shader_set_int: unsafe extern "C" fn(u64, u32, u32, *const c_char, i32) -> BaStatus,
    pub shader_set_vec:
        unsafe extern "C" fn(u64, u32, u32, *const c_char, *const f32) -> BaStatus,
    pub shader_set_str:
        unsafe extern "C" fn(u64, u32, u32, *const c_char, *const c_char) -> BaStatus,
    pub shader_set_bool: unsafe extern "C" fn(u64, u32, u32, *const c_char, u32) -> BaStatus,
    pub shader_set_image: unsafe extern "C" fn(u64, u32, u32, *const c_char) -> BaStatus,
    pub shader_set_ramp:
        unsafe extern "C" fn(u64, u32, u32, *const f32, *const f32, usize) -> BaStatus,
    pub shader_link:
        unsafe extern "C" fn(u64, u32, u32, *const c_char, u32, *const c_char) -> BaStatus,
    pub shader_output:
        unsafe extern "C" fn(u64, u32, *const c_char, u32, *const c_char) -> BaStatus,
    pub scene_decal:
        unsafe extern "C" fn(u64, u32, *const c_char, *const BaDecal, *mut u32) -> BaStatus,
    pub mesh_set_attribute:
        unsafe extern "C" fn(u64, u32, *const c_char, u32, u32, *const f32, usize) -> BaStatus,
    pub mesh_add_shape_key:
        unsafe extern "C" fn(u64, u32, *const c_char, *const f32, usize, *mut u32) -> BaStatus,
    pub mesh_set_shape_key: extern "C" fn(u64, u32, u32, f32) -> BaStatus,
    pub mesh_key_shape_key: extern "C" fn(u64, u32, u32, u32, f32) -> BaStatus,
    pub object_set_visibility: extern "C" fn(u64, u32, u32, u32, u32) -> BaStatus,
    pub scene_curves: unsafe extern "C" fn(
        u64,
        *const c_char,
        u32,
        *const f32,
        *const f32,
        usize,
        *const u32,
        usize,
        *mut u32,
    ) -> BaStatus,
    pub scene_cloth: unsafe extern "C" fn(
        u64,
        u32,
        *const BaCloth,
        *const f32,
        usize,
        *const u32,
        usize,
    ) -> BaStatus,
    pub scene_soft_body: unsafe extern "C" fn(
        u64,
        u32,
        *const BaCloth,
        *const BaSoftBody,
        *const f32,
        usize,
        *const u32,
        usize,
    ) -> BaStatus,
    pub scene_hair:
        unsafe extern "C" fn(u64, u32, *const BaHair, *const f32, usize) -> BaStatus,
    pub scene_rigid:
        unsafe extern "C" fn(u64, *const BaRigid, *const BaBody, usize) -> BaStatus,
    pub scene_hdri: unsafe extern "C" fn(u64, *const c_char, f32, f32) -> BaStatus,
    pub scene_sky: extern "C" fn(u64, f32, f32, f32) -> BaStatus,
    pub scene_atmosphere: extern "C" fn(u64, f32, f32, f32, f32) -> BaStatus,
    pub scene_shot: unsafe extern "C" fn(u64, u32, *const c_char, *const BaCamera) -> BaStatus,
    pub scene_beat: unsafe extern "C" fn(u64, u32, *const c_char) -> BaStatus,
    pub scene_light: unsafe extern "C" fn(u64, *const BaLight) -> BaStatus,
    pub scene_jet: unsafe extern "C" fn(u64, *const c_char, u32, *const BaJet) -> BaStatus,
    pub scene_rain: unsafe extern "C" fn(u64, u32, *const BaRain) -> BaStatus,
    pub scene_fluid: unsafe extern "C" fn(
        u64,
        *const c_char,
        u32,
        *const BaJet,
        *const BaLiquidLook,
        *const BaCollider,
        usize,
        u32,
        f32,
    ) -> BaStatus,
    pub scene_weather: unsafe extern "C" fn(
        u64,
        *const c_char,
        u32,
        *const BaRain,
        *const BaLiquidLook,
        *const BaWeather,
        *const c_char,
        *const c_char,
    ) -> BaStatus,
    pub scene_smoke: unsafe extern "C" fn(u64, *const BaSmoke, *mut u32) -> BaStatus,
    pub scene_vdb: unsafe extern "C" fn(u64, u32, u32, *const c_char) -> BaStatus,
    pub scene_sequence: unsafe extern "C" fn(u64, u32, *const c_char) -> BaStatus,
    pub scene_frame: extern "C" fn(u64, u32) -> BaStatus,
    pub scene_render: unsafe extern "C" fn(
        u64,
        *const BaFilm,
        *const c_char,
        *const u32,
        usize,
        *const c_char,
    ) -> BaStatus,
    pub scene_bake: unsafe extern "C" fn(
        u64,
        *const BaFilm,
        *const c_char,
        u32,
        u32,
        *const c_char,
        u32,
        *const c_char,
        *const c_char,
    ) -> BaStatus,
    pub scene_render_aovs: unsafe extern "C" fn(
        u64,
        *const BaFilm,
        *const c_char,
        u32,
        *const c_char,
        *const c_char,
    ) -> BaStatus,
    pub fluid_create: unsafe extern "C" fn(*const BaWakeConfig, *mut u64) -> BaStatus,
    pub fluid_step_ns: unsafe extern "C" fn(u64, u64) -> BaStatus,
    pub fluid_read_mask:
        unsafe extern "C" fn(u64, u32, *mut f32, usize, *mut usize) -> BaStatus,
    pub fluid_free: unsafe extern "C" fn(u64) -> BaStatus,
    pub render_bsg1: unsafe extern "C" fn(
        *const c_char,
        *const c_char,
        *const c_char,
        *const c_char,
        *const c_char,
        *const c_char,
    ) -> BaStatus,
    pub render_bsg1_with_options: unsafe extern "C" fn(
        *const c_char,
        *const c_char,
        *const c_char,
        *const c_char,
        *const c_char,
        *const c_char,
        *const BaRenderOptions,
    ) -> BaStatus,
    pub image_from_rgba8: unsafe extern "C" fn(
        u64,
        *const c_char,
        u32,
        u32,
        *const u8,
        *const c_char,
        *const c_char,
        *mut u32,
    ) -> BaStatus,
    pub image_from_rgba32f: unsafe extern "C" fn(
        u64,
        *const c_char,
        u32,
        u32,
        *const f32,
        *const c_char,
        *const c_char,
        *mut u32,
    ) -> BaStatus,
    pub image_load: unsafe extern "C" fn(
        u64,
        *const c_char,
        *const c_char,
        *const c_char,
        *mut u32,
    ) -> BaStatus,
    pub image_save_png: unsafe extern "C" fn(u64, u32, *const c_char) -> BaStatus,
    pub image_udim: unsafe extern "C" fn(
        u64,
        *const c_char,
        *const [u32; 2],
        usize,
        *const c_char,
        *const c_char,
        *mut u32,
    ) -> BaStatus,
    pub shader_set_image_id: extern "C" fn(u64, u32, u32, u32) -> BaStatus,
    pub scene_map_image: extern "C" fn(u64, u32, u32, u32, f32) -> BaStatus,
    pub mesh_set_uv_named:
        unsafe extern "C" fn(u64, u32, *const c_char, *const f32, usize) -> BaStatus,
    pub mesh_uv_unwrap:
        unsafe extern "C" fn(u64, u32, *const c_char, *const c_char, f32) -> BaStatus,
    pub texture_extract:
        unsafe extern "C" fn(u64, u32, *const f64, u32, u32, *mut u32) -> BaStatus,
    pub texture_delight: unsafe extern "C" fn(u64, u32, f32, f32, *mut u32) -> BaStatus,
    pub texture_project: unsafe extern "C" fn(
        u64,
        u32,
        *const c_char,
        *const BaPhoto,
        usize,
        u32,
        u32,
        *mut u32,
        *mut f64,
    ) -> BaStatus,
    pub scene_find_mesh: unsafe extern "C" fn(u64, *const c_char, *mut u32) -> BaStatus,
    pub scene_views: unsafe extern "C" fn(
        u64,
        *const BaFilm,
        *const c_char,
        u32,
        *const c_char,
        *const u32,
        usize,
        u32,
        u32,
        *const c_char,
    ) -> BaStatus,
    pub camera_fit: unsafe extern "C" fn(
        u64,
        *const u32,
        usize,
        u32,
        u32,
        f32,
        f32,
        f32,
        f32,
        *mut BaCamera,
    ) -> BaStatus,
    pub camera_project:
        unsafe extern "C" fn(*const BaCamera, u32, u32, *const f32, u32, *mut f32) -> BaStatus,
    pub spatial_clearance_exact:
        unsafe extern "C" fn(u64, u32, u32, *mut BaClearance) -> BaStatus,
    pub spatial_overlaps: unsafe extern "C" fn(
        u64,
        *const u32,
        usize,
        *mut BaOverlap,
        usize,
        *mut usize,
    ) -> BaStatus,
    pub spatial_section: unsafe extern "C" fn(
        u64,
        u32,
        *const f64,
        *const f64,
        *mut BaSegment,
        usize,
        *mut usize,
    ) -> BaStatus,
    pub image_stats: unsafe extern "C" fn(*const c_char, *mut BaImageStats) -> BaStatus,
    pub image_diff:
        unsafe extern "C" fn(*const c_char, *const c_char, *const c_char, *mut BaDiff) -> BaStatus,
    pub visual_diff:
        unsafe extern "C" fn(*const c_char, *const c_char, *const c_char, *mut BaDiff) -> BaStatus,
    pub visual_diff_scenes: unsafe extern "C" fn(
        u64,
        u32,
        u64,
        u32,
        *const BaFilm,
        *const c_char,
        *const c_char,
        *mut BaDiff,
    ) -> BaStatus,
    pub scene_find_material: unsafe extern "C" fn(u64, *const c_char, *mut u32) -> BaStatus,
    pub scene_set_pbr: unsafe extern "C" fn(u64, u32, *const BaPbr) -> BaStatus,
    pub scene_clear_lights: extern "C" fn(u64) -> BaStatus,
    pub scene_set_light: unsafe extern "C" fn(u64, u32, *const BaLight) -> BaStatus,
    pub scene_light_count: unsafe extern "C" fn(u64, *mut u32) -> BaStatus,
    pub scene_remove_mesh: extern "C" fn(u64, u32) -> BaStatus,
    pub ext_discover: unsafe extern "C" fn(*const c_char, *mut u32) -> BaStatus,
    pub ext_load: unsafe extern "C" fn(*const c_char, *mut u8, usize, *mut usize) -> BaStatus,
    pub ext_call: unsafe extern "C" fn(
        u64,
        *const c_char,
        *const u8,
        usize,
        *mut u8,
        usize,
        *mut usize,
    ) -> BaStatus,
    pub ext_state_get: unsafe extern "C" fn(
        u64,
        *const c_char,
        *const c_char,
        *mut u8,
        usize,
        *mut usize,
    ) -> BaStatus,
    pub ext_state_set: unsafe extern "C" fn(
        u64,
        *const c_char,
        *const c_char,
        *const u8,
        usize,
    ) -> BaStatus,
    pub ext_eval: unsafe extern "C" fn(
        *const c_char,
        *const u8,
        usize,
        f32,
        *const u8,
        usize,
        *mut u8,
        usize,
        *mut usize,
    ) -> BaStatus,
    pub ext_panel: unsafe extern "C" fn(
        *const c_char,
        *const u8,
        usize,
        *mut u8,
        usize,
        *mut usize,
    ) -> BaStatus,
    pub ext_overlay: unsafe extern "C" fn(
        *const c_char,
        *const u8,
        usize,
        f32,
        *mut u8,
        usize,
        *mut usize,
    ) -> BaStatus,
    pub armature_set_bone_pose: unsafe extern "C" fn(
        u64,
        u32,
        *const c_char,
        u32,
        *const f32,
        *const f32,
    ) -> BaStatus,
    pub anim_solve_fullbody_ik: unsafe extern "C" fn(
        u64,
        u32,
        u32,
        *const c_char,
        u32,
        *const f32,
        *const f32,
        u32,
    ) -> BaStatus,
    pub scene_render_sequence: unsafe extern "C" fn(
        u64,
        *const BaFilm,
        *const c_char,
        *const c_char,
        *const c_char,
        *const u32,
        usize,
        *const BaSequenceOptions,
        Option<BaProgressFn>,
        *mut std::ffi::c_void,
    ) -> BaStatus,
    pub edit_encode_video: unsafe extern "C" fn(
        *const *const c_char,
        usize,
        *const BaAudioTrack,
        usize,
        *const BaVideoOptions,
        *const c_char,
    ) -> BaStatus,
    pub edit_encode_sequence: unsafe extern "C" fn(
        *const c_char,
        *const c_char,
        u32,
        u32,
        u32,
        *const BaAudioTrack,
        usize,
        *const BaVideoOptions,
        *const c_char,
    ) -> BaStatus,
    pub scene_render_video: unsafe extern "C" fn(
        u64,
        *const BaFilm,
        *const c_char,
        *const c_char,
        *const BaSequenceOptions,
        *const BaAudioTrack,
        usize,
        *const BaVideoOptions,
        *const c_char,
        Option<BaProgressFn>,
        *mut std::ffi::c_void,
    ) -> BaStatus,
    pub scene_render_beats: unsafe extern "C" fn(
        u64,
        *const BaFilm,
        *const c_char,
        *const c_char,
        *const BaBeatMark,
        usize,
        *const BaBeatsOptions,
        Option<BaProgressFn>,
        *mut std::ffi::c_void,
    ) -> BaStatus,
    pub scene_liquid: unsafe extern "C" fn(
        u64,
        *const c_char,
        u32,
        *const BaLiquidDomain,
        *const BaLiquidLook,
        *const BaEmitter,
        usize,
        *const BaObstacle,
        usize,
    ) -> BaStatus,
    pub scene_update_mesh: unsafe extern "C" fn(
        u64,
        u32,
        *const f32,
        usize,
        *const f32,
        usize,
        *const u32,
        usize,
    ) -> BaStatus,
    pub mesh_bevel: extern "C" fn(u64, u32, f32, u32, f32, u32) -> BaStatus,
    pub mesh_subdivide: extern "C" fn(u64, u32, u32, f32) -> BaStatus,
    pub mesh_extrude: extern "C" fn(u64, u32, f32, f32, f32, f32) -> BaStatus,
    pub mesh_solidify: extern "C" fn(u64, u32, f32, f32) -> BaStatus,
    pub mesh_smooth_verts: extern "C" fn(u64, u32, f32, u32) -> BaStatus,
    pub mesh_recalc_normals: extern "C" fn(u64, u32, u32) -> BaStatus,
    pub mesh_merge_by_distance: extern "C" fn(u64, u32, f32) -> BaStatus,
    pub mesh_remesh: extern "C" fn(u64, u32, f32) -> BaStatus,
    pub mesh_decimate: extern "C" fn(u64, u32, f32) -> BaStatus,
    pub mesh_shrinkwrap: extern "C" fn(u64, u32, u32, f32) -> BaStatus,
    pub mesh_array: extern "C" fn(u64, u32, u32, f32, f32, f32) -> BaStatus,
    pub mesh_mirror_axes: extern "C" fn(u64, u32, u32) -> BaStatus,
    pub mesh_add_modifier:
        unsafe extern "C" fn(u64, u32, *const c_char, *const BaModifierSpec) -> BaStatus,
    pub mesh_clear_modifiers: extern "C" fn(u64, u32) -> BaStatus,
    pub mesh_set_vertex_group:
        unsafe extern "C" fn(u64, u32, *const c_char, *const f32, usize) -> BaStatus,
    pub mesh_set_creases: unsafe extern "C" fn(u64, u32, *const f32, usize) -> BaStatus,
    pub mesh_set_sharp_edges: unsafe extern "C" fn(u64, u32, *const u32, usize) -> BaStatus,
    pub scene_add_light: unsafe extern "C" fn(u64, *const BaLight, *mut u32) -> BaStatus,
    pub light_key_energy: extern "C" fn(u64, u32, u32, f32) -> BaStatus,
    pub light_key_color: extern "C" fn(u64, u32, u32, f32, f32, f32) -> BaStatus,
    pub light_key_temperature: extern "C" fn(u64, u32, u32, f32) -> BaStatus,
    pub light_set_spread: extern "C" fn(u64, u32, f32) -> BaStatus,
    pub light_set_visibility: extern "C" fn(u64, u32, u32) -> BaStatus,
    pub scene_world_fog: unsafe extern "C" fn(u64, *const BaWorldFog) -> BaStatus,
    pub scene_world_sky: unsafe extern "C" fn(u64, *const BaWorldSky) -> BaStatus,
    pub scene_world_hdri_ex:
        unsafe extern "C" fn(u64, *const c_char, f32, f32, *const f32) -> BaStatus,
    pub scene_camera_set_ex: unsafe extern "C" fn(u64, *const BaCameraEx) -> BaStatus,
    pub camera_key_loc: extern "C" fn(u64, u32, f32, f32, f32) -> BaStatus,
    pub camera_key_target: extern "C" fn(u64, u32, f32, f32, f32) -> BaStatus,
    pub camera_key_lens: extern "C" fn(u64, u32, f32) -> BaStatus,
    pub camera_key_dof: extern "C" fn(u64, u32, f32, f32) -> BaStatus,
    pub camera_set_shutter: extern "C" fn(u64, f32) -> BaStatus,
    pub anim_set_interpolation: extern "C" fn(u64, u32, u32, u32) -> BaStatus,
    pub object_add_constraint: extern "C" fn(u64, u32, u32, u32, f32, u32, u32) -> BaStatus,
    pub object_clear_constraints: extern "C" fn(u64, u32) -> BaStatus,
    pub scene_add_force_field: unsafe extern "C" fn(u64, *const BaForceField) -> BaStatus,
    pub scene_clear_force_fields: extern "C" fn(u64) -> BaStatus,
    pub scene_cloth_vgroup: unsafe extern "C" fn(
        u64,
        u32,
        *const BaCloth,
        *const c_char,
        *const u32,
        usize,
    ) -> BaStatus,
    pub scene_cloth_ex: unsafe extern "C" fn(
        u64,
        u32,
        *const BaCloth,
        *const f32,
        usize,
        *const BaColliderConfig,
        usize,
    ) -> BaStatus,
    pub scene_soft_body_vgroup: unsafe extern "C" fn(
        u64,
        u32,
        *const BaCloth,
        *const BaSoftBody,
        *const c_char,
        *const u32,
        usize,
    ) -> BaStatus,
    pub scene_hair_ex: unsafe extern "C" fn(
        u64,
        u32,
        *const BaHair,
        *const f32,
        usize,
        *const u32,
        usize,
    ) -> BaStatus,
    pub scene_smoke_ex: unsafe extern "C" fn(
        u64,
        *const BaSmokeEx,
        *const BaGasEmitter,
        usize,
        *const u32,
        usize,
        *mut u32,
    ) -> BaStatus,
    pub scene_set_color_config: unsafe extern "C" fn(u64, *const BaColorConfig) -> BaStatus,
    pub scene_set_glare: unsafe extern "C" fn(u64, *const BaGlareConfig) -> BaStatus,
    pub image_apply_glare:
        unsafe extern "C" fn(*const c_char, *const BaGlareConfig, *const c_char) -> BaStatus,
    pub scene_render_exr: unsafe extern "C" fn(
        u64,
        *const BaFilm,
        *const c_char,
        u32,
        *const c_char,
        u32,
        u32,
        *const c_char,
    ) -> BaStatus,
    pub scene_bake_selected:
        unsafe extern "C" fn(u64, u32, *const BaBakeConfig, *const c_char) -> BaStatus,
    pub scene_import_asset: unsafe extern "C" fn(u64, *const c_char, *mut u32) -> BaStatus,
    pub scene_export_asset: unsafe extern "C" fn(u64, u32, *const c_char) -> BaStatus,
    pub scene_open_native: unsafe extern "C" fn(*const c_char, *mut u64) -> BaStatus,
    pub scene_info: unsafe extern "C" fn(u64, *mut BaSceneInfo) -> BaStatus,
    pub scene_get_frame: unsafe extern "C" fn(u64, *mut i32) -> BaStatus,
    pub scene_set_frame_range: extern "C" fn(u64, i32, i32) -> BaStatus,
    pub scene_set_fps: extern "C" fn(u64, u32, f32) -> BaStatus,
    pub scene_find_object: unsafe extern "C" fn(u64, *const c_char, *mut u32) -> BaStatus,
    pub scene_objects: unsafe extern "C" fn(
        u64,
        *const c_char,
        *mut u32,
        usize,
        *mut usize,
    ) -> BaStatus,
    pub scene_selected: unsafe extern "C" fn(u64, *mut u32, usize, *mut usize) -> BaStatus,
    pub scene_set_selected: unsafe extern "C" fn(u64, *const u32, usize, u32) -> BaStatus,
    pub scene_find_collection: unsafe extern "C" fn(u64, *const c_char, *mut u32) -> BaStatus,
    pub scene_collections: unsafe extern "C" fn(u64, *mut u32, usize, *mut usize) -> BaStatus,
    pub collection_name: unsafe extern "C" fn(u64, u32, *mut u8, usize, *mut usize) -> BaStatus,
    pub collection_objects: unsafe extern "C" fn(
        u64,
        u32,
        u32,
        *mut u32,
        usize,
        *mut usize,
    ) -> BaStatus,
    pub scene_materials: unsafe extern "C" fn(u64, *mut u32, usize, *mut usize) -> BaStatus,
    pub scene_lights: unsafe extern "C" fn(u64, *mut u32, usize, *mut usize) -> BaStatus,
    pub scene_cameras: unsafe extern "C" fn(u64, *mut u32, usize, *mut usize) -> BaStatus,
    pub scene_link_asset: unsafe extern "C" fn(
        u64,
        *const c_char,
        *const c_char,
        u32,
        *mut u32,
        usize,
        *mut usize,
    ) -> BaStatus,
    pub object_name: unsafe extern "C" fn(u64, u32, *mut u8, usize, *mut usize) -> BaStatus,
    pub object_kind: unsafe extern "C" fn(u64, u32, *mut u32) -> BaStatus,
    pub object_bounds: unsafe extern "C" fn(u64, u32, u32, *mut BaBounds) -> BaStatus,
    pub object_get_pos: unsafe extern "C" fn(u64, u32, *mut f32) -> BaStatus,
    pub object_get_rot: unsafe extern "C" fn(u64, u32, *mut f32) -> BaStatus,
    pub object_get_scale: unsafe extern "C" fn(u64, u32, *mut f32) -> BaStatus,
    pub object_move_by: extern "C" fn(u64, u32, f32, f32, f32) -> BaStatus,
    pub object_rotate_by: extern "C" fn(u64, u32, f32, f32, f32) -> BaStatus,
    pub object_get_parent: unsafe extern "C" fn(u64, u32, *mut u32, *mut u32) -> BaStatus,
    pub object_unparent: extern "C" fn(u64, u32) -> BaStatus,
    pub object_children: unsafe extern "C" fn(u64, u32, *mut u32, usize, *mut usize) -> BaStatus,
    pub object_duplicate: unsafe extern "C" fn(u64, u32, *const c_char, u32, *mut u32) -> BaStatus,
    pub object_delete: extern "C" fn(u64, u32) -> BaStatus,
    pub object_set_hidden: extern "C" fn(u64, u32, u32) -> BaStatus,
    pub object_is_hidden: unsafe extern "C" fn(u64, u32, *mut u32) -> BaStatus,
    pub object_place_on: extern "C" fn(u64, u32, u32, f32) -> BaStatus,
    pub object_align_to: extern "C" fn(u64, u32, u32, u32, u32) -> BaStatus,
    pub object_material_slots: unsafe extern "C" fn(
        u64,
        u32,
        *mut u32,
        usize,
        *mut usize,
    ) -> BaStatus,
    pub object_modifiers: unsafe extern "C" fn(u64, u32, *mut u8, usize, *mut usize) -> BaStatus,
    pub object_shape_keys: unsafe extern "C" fn(u64, u32, *mut u8, usize, *mut usize) -> BaStatus,
    pub object_attributes: unsafe extern "C" fn(u64, u32, *mut u8, usize, *mut usize) -> BaStatus,
    pub mesh_join: unsafe extern "C" fn(u64, u32, *const u32, usize) -> BaStatus,
    pub mesh_set_modifier_param: unsafe extern "C" fn(
        u64,
        u32,
        *const c_char,
        *const c_char,
        f32,
    ) -> BaStatus,
    pub mesh_remove_modifier: unsafe extern "C" fn(u64, u32, *const c_char) -> BaStatus,
    pub mesh_apply_modifiers: unsafe extern "C" fn(u64, u32) -> BaStatus,
    pub mesh_set_shape_key_name: unsafe extern "C" fn(u64, u32, *const c_char, f32) -> BaStatus,
    pub mesh_key_shape_key_name: unsafe extern "C" fn(
        u64,
        u32,
        *const c_char,
        u32,
        f32,
    ) -> BaStatus,
    pub material_name: unsafe extern "C" fn(u64, u32, *mut u8, usize, *mut usize) -> BaStatus,
    pub material_set_float: extern "C" fn(u64, u32, u32, f32) -> BaStatus,
    pub material_get_float: unsafe extern "C" fn(u64, u32, u32, *mut f32) -> BaStatus,
    pub material_set_color: extern "C" fn(u64, u32, u32, f32, f32, f32, f32) -> BaStatus,
    pub material_get_color: unsafe extern "C" fn(u64, u32, u32, *mut f32) -> BaStatus,
    pub light_find: unsafe extern "C" fn(u64, *const c_char, *mut u32) -> BaStatus,
    pub light_name: unsafe extern "C" fn(u64, u32, *mut u8, usize, *mut usize) -> BaStatus,
    pub light_as_object: unsafe extern "C" fn(u64, u32, *mut u32) -> BaStatus,
    pub light_get_pos: unsafe extern "C" fn(u64, u32, *mut f32) -> BaStatus,
    pub light_set_pos: extern "C" fn(u64, u32, f32, f32, f32) -> BaStatus,
    pub light_look_at: extern "C" fn(u64, u32, f32, f32, f32) -> BaStatus,
    pub light_set_energy: extern "C" fn(u64, u32, f32) -> BaStatus,
    pub light_get_energy: unsafe extern "C" fn(u64, u32, *mut f32) -> BaStatus,
    pub light_set_color: extern "C" fn(u64, u32, f32, f32, f32) -> BaStatus,
    pub light_get_color: unsafe extern "C" fn(u64, u32, *mut f32) -> BaStatus,
    pub light_set_temperature: extern "C" fn(u64, u32, f32) -> BaStatus,
    pub light_set_shadow: extern "C" fn(u64, u32, u32) -> BaStatus,
    pub camera_find: unsafe extern "C" fn(u64, *const c_char, *mut u32) -> BaStatus,
    pub camera_active: unsafe extern "C" fn(u64, *mut u32) -> BaStatus,
    pub camera_set_active: extern "C" fn(u64, u32) -> BaStatus,
    pub camera_add: unsafe extern "C" fn(u64, *const c_char, *const BaCamera, *mut u32) -> BaStatus,
    pub camera_name: unsafe extern "C" fn(u64, u32, *mut u8, usize, *mut usize) -> BaStatus,
    pub camera_as_object: unsafe extern "C" fn(u64, u32, *mut u32) -> BaStatus,
    pub camera_get_pos: unsafe extern "C" fn(u64, u32, *mut f32) -> BaStatus,
    pub camera_set_pos: extern "C" fn(u64, u32, f32, f32, f32) -> BaStatus,
    pub camera_look_at: extern "C" fn(u64, u32, f32, f32, f32) -> BaStatus,
    pub camera_set_lens: extern "C" fn(u64, u32, f32) -> BaStatus,
    pub camera_get_lens: unsafe extern "C" fn(u64, u32, *mut f32) -> BaStatus,
    pub camera_set_dof: extern "C" fn(u64, u32, f32, f32) -> BaStatus,
    pub camera_set_shift: extern "C" fn(u64, u32, f32, f32) -> BaStatus,
    pub camera_frame_object: extern "C" fn(u64, u32, u32, f32) -> BaStatus,
    pub scene_snow: unsafe extern "C" fn(
        u64,
        *const BaSnowConfig,
        *const BaSnowMaterial,
        usize,
        *const BaSnowSolid,
        usize,
        *const BaSnowCover,
        usize,
        *const u32,
        usize,
        *const BaSnowVolume,
        usize,
        *const BaSnowWind,
        *const BaSnowFall,
        *const BaSnowPowder,
        *const BaSnowLook,
        *const c_char,
        *mut u32,
    ) -> BaStatus,
    pub scene_snow_stats: unsafe extern "C" fn(u64, u32, *mut BaSnowStats) -> BaStatus,
    pub scene_snow_contact: unsafe extern "C" fn(u64, u32, u32, *mut f32) -> BaStatus,
    pub snow_material: unsafe extern "C" fn(*const c_char, *mut BaSnowMaterial) -> BaStatus,
    pub scene_curves_uv: unsafe extern "C" fn(
        u64,
        *const c_char,
        u32,
        *const f32,
        *const f32,
        usize,
        *const u32,
        usize,
        *const f32,
        *mut u32,
    ) -> BaStatus,
    pub curves_update: unsafe extern "C" fn(
        u64,
        u32,
        *const f32,
        *const f32,
        usize,
    ) -> BaStatus,
    pub curves_set_attribute: unsafe extern "C" fn(
        u64,
        u32,
        *const c_char,
        u32,
        u32,
        *const f32,
        usize,
    ) -> BaStatus,
    pub scene_curves_shape: extern "C" fn(
        u64,
        u32,
        u32,
    ) -> BaStatus,
    pub ext_root: unsafe extern "C" fn(
        *const c_char,
        *mut u8,
        usize,
        *mut usize,
    ) -> BaStatus,
    pub ext_library: unsafe extern "C" fn(
        *const c_char,
        *mut u8,
        usize,
        *mut usize,
    ) -> BaStatus,
    pub actor_bind: unsafe extern "C" fn(
        u64,
        *const c_char,
        *const c_char,
        *const u8,
        usize,
        *mut u32,
    ) -> BaStatus,
    pub actor_unbind: unsafe extern "C" fn(
        u64,
        *const c_char,
        u32,
    ) -> BaStatus,
    pub actor_update: unsafe extern "C" fn(
        u64,
        *const c_char,
    ) -> BaStatus,
    pub actor_parts: unsafe extern "C" fn(
        u64,
        *const c_char,
        *mut u32,
        usize,
        *mut usize,
    ) -> BaStatus,
    pub actor_part: unsafe extern "C" fn(
        u64,
        *const c_char,
        *const c_char,
        *mut u32,
    ) -> BaStatus,
    pub actor_eval: unsafe extern "C" fn(
        u64,
        *const c_char,
        f32,
        *mut u8,
        usize,
        *mut usize,
    ) -> BaStatus,
    pub actor_channel_set: unsafe extern "C" fn(
        u64,
        *const c_char,
        *const c_char,
        u32,
        *const f32,
        u32,
    ) -> BaStatus,
    pub actor_channel_keys: unsafe extern "C" fn(
        u64,
        *const c_char,
        *const c_char,
        u32,
        *const f32,
        *const f32,
        *const u32,
        usize,
        u32,
    ) -> BaStatus,
    pub actor_channel_get: unsafe extern "C" fn(
        u64,
        *const c_char,
        *const c_char,
        f32,
        *mut BaChannelValue,
    ) -> BaStatus,
    pub actor_channel_clear: unsafe extern "C" fn(
        u64,
        *const c_char,
        *const c_char,
    ) -> BaStatus,
    pub actor_apply: unsafe extern "C" fn(
        u64,
        *const c_char,
        *const c_char,
        *const c_char,
        f32,
        u32,
    ) -> BaStatus,
    pub actor_bake: unsafe extern "C" fn(
        u64,
        *const c_char,
        *const crate::BaActorBake,
        *const c_char,
    ) -> BaStatus,
    pub actor_bake_clear: unsafe extern "C" fn(u64, *const c_char) -> BaStatus,
    pub actor_bake_info:
        unsafe extern "C" fn(u64, *const c_char, *mut crate::BaActorBakeInfo) -> BaStatus,
    pub scene_render_ex: unsafe extern "C" fn(
        u64,
        *const BaFilm,
        *const c_char,
        *const u32,
        usize,
        u32,
        *const c_char,
    ) -> BaStatus,
    pub scene_couple_snow_liquid:
        unsafe extern "C" fn(u64, *const BaSnowLiquidCoupling) -> BaStatus,
    pub scene_bake_ex: unsafe extern "C" fn(
        u64,
        u32,
        *const u32,
        usize,
        *const c_char,
    ) -> BaStatus,
    pub mesh_uv_layers: unsafe extern "C" fn(
        u64,
        u32,
        *mut c_char,
        usize,
        *mut usize,
    ) -> BaStatus,
    pub mesh_uv_add: unsafe extern "C" fn(u64, u32, *const c_char) -> BaStatus,
    pub mesh_uv_remove: unsafe extern "C" fn(u64, u32, *const c_char) -> BaStatus,
    pub mesh_uv_set_active:
        unsafe extern "C" fn(u64, u32, *const c_char, u32) -> BaStatus,
    pub mesh_uv_smart_project:
        unsafe extern "C" fn(u64, u32, *const c_char, f32, f32) -> BaStatus,
    pub mesh_uv_lightmap_pack:
        unsafe extern "C" fn(u64, u32, *const c_char, f32) -> BaStatus,
    pub mesh_attr_names: unsafe extern "C" fn(
        u64,
        u32,
        *mut c_char,
        usize,
        *mut usize,
    ) -> BaStatus,
    pub mesh_attr_add:
        unsafe extern "C" fn(u64, u32, *const c_char, u32, u32) -> BaStatus,
    pub mesh_attr_remove: unsafe extern "C" fn(u64, u32, *const c_char) -> BaStatus,
    pub mesh_attr_set_colors: unsafe extern "C" fn(
        u64,
        u32,
        *const c_char,
        u32,
        *const f32,
        usize,
    ) -> BaStatus,
    pub mesh_attr_read_colors: unsafe extern "C" fn(
        u64,
        u32,
        *const c_char,
        *mut f32,
        usize,
        *mut usize,
    ) -> BaStatus,
    pub object_set_material_slot:
        unsafe extern "C" fn(u64, u32, u32, u32) -> BaStatus,
    pub object_clear_materials: unsafe extern "C" fn(u64, u32) -> BaStatus,
    pub image_save_ex: unsafe extern "C" fn(u64, u32, *const c_char) -> BaStatus,
    pub image_pack: unsafe extern "C" fn(u64, u32) -> BaStatus,
    pub scene_save_blend_ex: unsafe extern "C" fn(
        u64,
        *const c_char,
        u32,
        u32,
        u32,
        u32,
    ) -> BaStatus,
    pub scene_export_asset_ex:
        unsafe extern "C" fn(u64, *const c_char, *const c_char) -> BaStatus,
    pub scene_purge_orphans: unsafe extern "C" fn(u64, *mut u32) -> BaStatus,
    pub object_poly_count:
        unsafe extern "C" fn(u64, u32, *mut u64, *mut u64, *mut u64) -> BaStatus,
    pub scene_snow_materialize:
        unsafe extern "C" fn(u64, u32, u32, *const c_char, *mut u32) -> BaStatus,
    pub scene_snow_bake_maps:
        unsafe extern "C" fn(u64, u32, u32, *const c_char) -> BaStatus,
    pub scene_find_image:
        unsafe extern "C" fn(u64, *const c_char, *mut u32) -> BaStatus,
    pub host_arg_count: unsafe extern "C" fn(*mut u32) -> BaStatus,
    pub host_arg_get: unsafe extern "C" fn(
        *const c_char,
        *mut u8,
        usize,
        *mut usize,
        *mut u32,
    ) -> BaStatus,
    pub host_arg_at: unsafe extern "C" fn(
        u32,
        *mut u8,
        usize,
        *mut usize,
        *mut u8,
        usize,
        *mut usize,
    ) -> BaStatus,
    pub scene_set_render_engine: unsafe extern "C" fn(u64, *const c_char) -> BaStatus,
    pub scene_garments: SceneGarments,
    pub scene_garment_stats: unsafe extern "C" fn(u64, u32, *mut BaGarmentStats) -> BaStatus,
    pub garment_material:
        unsafe extern "C" fn(*const c_char, *mut BaGarmentMaterial) -> BaStatus,
    pub scene_get_render_settings:
        unsafe extern "C" fn(u64, *mut crate::BaRenderSettings) -> BaStatus,
    pub scene_set_render_settings:
        unsafe extern "C" fn(u64, *const crate::BaRenderSettings) -> BaStatus,
    pub light_link: unsafe extern "C" fn(u64, u32, u32, *const u32, usize, u32) -> BaStatus,
    pub mesh_read: unsafe extern "C" fn(
        u64,
        u32,
        u32,
        *mut crate::BaMeshInfo,
        *mut f32,
        *mut f32,
        *mut u32,
        *mut u32,
        *mut u32,
        *mut u8,
        *mut u32,
        *mut u32,
        *mut u32,
    ) -> BaStatus,
    pub scene_set_view_curves: unsafe extern "C" fn(
        u64,
        *const crate::BaViewCurves,
        *const crate::BaCurvePoint,
        usize,
    ) -> BaStatus,
    pub links_new: unsafe extern "C" fn(
        *const f32,
        usize,
        *const crate::BaLinksRod,
        usize,
        *const crate::BaLinksBody,
        usize,
        *const f32,
        usize,
        *const crate::BaLinksJoint,
        usize,
        *const crate::BaLinksCollider,
        usize,
        *const u32,
        usize,
        *const u32,
        usize,
        *mut crate::BaLinks,
    ) -> BaStatus,
    pub links_pose: unsafe extern "C" fn(
        crate::BaLinks,
        *const f32,
        usize,
        *const f32,
        usize,
    ) -> BaStatus,
    pub links_step: unsafe extern "C" fn(
        crate::BaLinks,
        *const crate::BaLinksStep,
        *const f32,
        usize,
        *const f32,
        usize,
        *mut crate::BaLinksStats,
    ) -> BaStatus,
    pub links_read: unsafe extern "C" fn(
        crate::BaLinks,
        *mut f32,
        usize,
        *mut f32,
        usize,
        *mut f32,
        usize,
    ) -> BaStatus,
    pub links_free: extern "C" fn(crate::BaLinks) -> BaStatus,
    pub scene_set_film_engine: unsafe extern "C" fn(u64, *const c_char, *mut u32) -> BaStatus,
    pub scene_garments_ex: SceneGarmentsEx,
    pub scene_hair_groom: unsafe extern "C" fn(
        u64,
        u32,
        *const crate::BaHairGroom,
        u32,
        *const f32,
        usize,
        *const f32,
        usize,
        *const u32,
        usize,
    ) -> BaStatus,
    pub scene_hair_settle: unsafe extern "C" fn(
        u64,
        u32,
        *const crate::BaHairGroom,
        u32,
        *const f32,
        usize,
        *const f32,
        usize,
        *const u32,
        usize,
        *mut crate::BaHairSettleStats,
    ) -> BaStatus,
    pub scene_fur_children: unsafe extern "C" fn(
        u64,
        u32,
        u32,
        u32,
        *const c_char,
        *const crate::BaFurLayer,
        usize,
        *const f32,
        usize,
        *const u32,
        usize,
        *mut u32,
    ) -> BaStatus,
    pub scene_hair_groom_ex: unsafe extern "C" fn(
        u64,
        u32,
        *const crate::BaHairGroom,
        u32,
        *const f32,
        usize,
        *const f32,
        usize,
        *const u32,
        usize,
        *const f32,
        usize,
    ) -> BaStatus,
    pub scene_hair_settle_ex: unsafe extern "C" fn(
        u64,
        u32,
        *const crate::BaHairGroom,
        u32,
        *const f32,
        usize,
        *const f32,
        usize,
        *const u32,
        usize,
        *const f32,
        usize,
        *mut crate::BaHairSettleStats,
    ) -> BaStatus,
    pub hair_settle_raw: unsafe extern "C" fn(
        *const crate::BaHairGroom,
        *const crate::BaHairRawInput,
        *mut f32,
        *mut crate::BaHairSettleStats,
    ) -> BaStatus,
    pub hair_step_raw: unsafe extern "C" fn(
        *const crate::BaHairGroom,
        *const crate::BaHairRawInput,
        *mut f32,
        *mut f32,
        *mut crate::BaHairSettleStats,
    ) -> BaStatus,
    pub fur_children_raw: unsafe extern "C" fn(
        *const crate::BaHairRawInput,
        *const f32,
        *const crate::BaFurLayer,
        usize,
        *const f32,
        usize,
        *const u32,
        usize,
        *mut crate::BaFurChildrenRaw,
    ) -> BaStatus,
    pub fur_children_raw_free: unsafe extern "C" fn(*mut crate::BaFurChildrenRaw) -> BaStatus,
    pub soft_step_raw: unsafe extern "C" fn(*const crate::BaSoftRawInput, *mut [f32; 3]) -> BaStatus,
    pub soft_layer_raw: unsafe extern "C" fn(
        *const crate::BaSoftLayer, usize, *const [f32; 4], usize, u32, *mut crate::BaSoftResponse,
    ) -> BaStatus,
    pub soft_skin_raw: unsafe extern "C" fn(
        *mut [f32; 3], usize, *const [u32; 3], usize, *const crate::BaSoftConstraint,
        *const crate::BaSoftCapsule, usize,
    ) -> BaStatus,
    pub scene_snow_look: unsafe extern "C" fn(u64, *mut u32) -> BaStatus,
    pub set_last_error: unsafe extern "C" fn(*const u8, usize),
    pub scene_snow_vertex_contact:
        unsafe extern "C" fn(u64, u32, u32, *mut f32, usize, *mut usize) -> BaStatus,
    pub scene_snow_apply_contact: unsafe extern "C" fn(u64, u32, u32) -> BaStatus,
    pub cloth_settle_raw: unsafe extern "C" fn(
        *const crate::BaClothRawInput,
        *mut f32,
        *mut f32,
    ) -> BaStatus,
    pub cloth_folds_raw: unsafe extern "C" fn(
        *const f32,
        *const f32,
        usize,
        *const u32,
        usize,
        *const crate::BaClothBendHinge,
        usize,
        *mut f32,
        *mut f32,
    ) -> BaStatus,
    pub hair_clamp_raw: unsafe extern "C" fn(
        *const u32,
        usize,
        *const f32,
        *const f32,
        usize,
        *const f32,
        usize,
        *const u32,
        usize,
        f32,
        f32,
        u32,
        *mut f32,
        *mut u32,
    ) -> BaStatus,
    pub links_speed: unsafe extern "C" fn(crate::BaLinks, *const f32, usize) -> BaStatus,
    pub links_pairs:
        unsafe extern "C" fn(crate::BaLinks, *const crate::BaLinksPair, usize) -> BaStatus,
    pub armature_bones:
        unsafe extern "C" fn(u64, u32, *mut u8, usize, *mut usize) -> BaStatus,
    pub armature_bone_matrix:
        unsafe extern "C" fn(u64, u32, *const c_char, f32, *mut f32) -> BaStatus,
    pub object_parent_bone: unsafe extern "C" fn(u64, u32, u32, *const c_char) -> BaStatus,
    pub armature_put: unsafe extern "C" fn(
        u64,
        u32,
        *const crate::BaBoneDef,
        usize,
        *const u8,
        usize,
    ) -> BaStatus,
    pub armature_key_bones: unsafe extern "C" fn(
        u64,
        u32,
        *const c_char,
        u32,
        *const f32,
        usize,
        *const u8,
        usize,
        usize,
        *const f32,
        *const f32,
    ) -> BaStatus,
    pub armature_add_ik: unsafe extern "C" fn(
        u64,
        u32,
        *const c_char,
        u32,
        *const c_char,
        u32,
        *const c_char,
        f32,
        u32,
        u32,
    ) -> BaStatus,
    pub scene_instances: unsafe extern "C" fn(
        u64,
        *const c_char,
        u32,
        *const f32,
        usize,
        *mut u32,
    ) -> BaStatus,
    pub scene_instances_trs: unsafe extern "C" fn(
        u64,
        *const c_char,
        u32,
        *const f32,
        *const f32,
        u32,
        *const f32,
        u32,
        usize,
        *mut u32,
    ) -> BaStatus,
    pub scene_point_cloud: unsafe extern "C" fn(
        u64,
        *const c_char,
        *const f32,
        *const f32,
        usize,
        *mut u32,
    ) -> BaStatus,
    pub object_set_instance_ids: unsafe extern "C" fn(u64, u32, *const u32, usize) -> BaStatus,
    pub scene_liquid_ex: unsafe extern "C" fn(
        u64,
        *const c_char,
        u32,
        *const BaLiquidDomain,
        *const BaLiquidLook,
        *const BaEmitter,
        usize,
        *const BaObstacle,
        usize,
        *const BaLiquidOptions,
        *const BaWindowKey,
        usize,
        *const c_char,
        *const c_char,
    ) -> BaStatus,
    pub object_key_hidden: extern "C" fn(u64, u32, u32, u32) -> BaStatus,
    pub collection_new: unsafe extern "C" fn(u64, *const c_char, u32, *mut u32) -> BaStatus,
    pub collection_link_object: extern "C" fn(u64, u32, u32, u32) -> BaStatus,
    pub collection_link_child: extern "C" fn(u64, u32, u32, u32) -> BaStatus,
    pub id_set_property: unsafe extern "C" fn(u64, u32, u32, *const c_char, *const c_char) -> BaStatus,
}

pub static BA_HOST_API: BaHostApi = BaHostApi {
    abi_version: BA_HOST_ABI_VERSION,
    struct_size: size_of::<BaHostApi>() as u32,
    last_error: ba_last_error,
    scene_new: ba_scene_new,
    scene_open_blend: ba_scene_open_blend,
    scene_save_blend: ba_scene_save_blend,
    scene_free: ba_scene_free,
    scene_add_mesh: ba_scene_add_mesh,
    scene_set_transform: ba_scene_set_transform,
    scene_export_bsg1: ba_scene_export_bsg1,
    geonodes_eval: ba_geonodes_eval,
    anim_eval_frame: ba_anim_eval_frame,
    scene_primitive: ba_scene_primitive,
    scene_rounded_box: ba_scene_rounded_box,
    scene_shading: ba_scene_shading,
    scene_profile: ba_scene_profile,
    scene_modify: ba_scene_modify,
    scene_boolean: ba_scene_boolean,
    scene_clearance: ba_scene_clearance,
    scene_lint: ba_scene_lint,
    scene_blank: ba_scene_blank,
    scene_import: ba_scene_import,
    scene_part: ba_scene_part,
    scene_asset_pose: ba_scene_asset_pose,
    scene_motion: ba_scene_motion,
    scene_uv: ba_scene_uv,
    scene_pose: ba_scene_pose,
    scene_parent: ba_scene_parent,
    scene_material: ba_scene_material,
    scene_assign: ba_scene_assign,
    scene_texture: ba_scene_texture,
    scene_pbr: ba_scene_pbr,
    scene_map: ba_scene_map,
    scene_uv_scale: ba_scene_uv_scale,
    shader_node_add: ba_shader_node_add,
    shader_set_float: ba_shader_set_float,
    shader_set_int: ba_shader_set_int,
    shader_set_vec: ba_shader_set_vec,
    shader_set_str: ba_shader_set_str,
    shader_set_bool: ba_shader_set_bool,
    shader_set_image: ba_shader_set_image,
    shader_set_ramp: ba_shader_set_ramp,
    shader_link: ba_shader_link,
    shader_output: ba_shader_output,
    scene_decal: ba_scene_decal,
    mesh_set_attribute: ba_mesh_set_attribute,
    mesh_add_shape_key: ba_mesh_add_shape_key,
    mesh_set_shape_key: ba_mesh_set_shape_key,
    mesh_key_shape_key: ba_mesh_key_shape_key,
    object_set_visibility: ba_object_set_visibility,
    scene_curves: ba_scene_curves,
    scene_cloth: ba_scene_cloth,
    scene_soft_body: ba_scene_soft_body,
    scene_hair: ba_scene_hair,
    scene_rigid: ba_scene_rigid,
    scene_hdri: ba_scene_hdri,
    scene_sky: ba_scene_sky,
    scene_atmosphere: ba_scene_atmosphere,
    scene_shot: ba_scene_shot,
    scene_beat: ba_scene_beat,
    scene_light: ba_scene_light,
    scene_jet: ba_scene_jet,
    scene_rain: ba_scene_rain,
    scene_fluid: ba_scene_fluid,
    scene_weather: ba_scene_weather,
    scene_smoke: ba_scene_smoke,
    scene_vdb: ba_scene_vdb,
    scene_sequence: ba_scene_sequence,
    scene_frame: ba_scene_frame,
    scene_render: ba_scene_render,
    scene_bake: ba_scene_bake,
    scene_render_aovs: ba_scene_render_aovs,
    fluid_create: ba_fluid_create,
    fluid_step_ns: ba_fluid_step_ns,
    fluid_read_mask: ba_fluid_read_mask,
    fluid_free: ba_fluid_free,
    render_bsg1: ba_render_bsg1,
    render_bsg1_with_options: ba_render_bsg1_with_options,
    image_from_rgba8: ba_image_from_rgba8,
    image_from_rgba32f: ba_image_from_rgba32f,
    image_load: ba_image_load,
    image_save_png: ba_image_save_png,
    image_udim: ba_image_udim,
    shader_set_image_id: ba_shader_set_image_id,
    scene_map_image: ba_scene_map_image,
    mesh_set_uv_named: ba_mesh_set_uv_named,
    mesh_uv_unwrap: ba_mesh_uv_unwrap,
    texture_extract: ba_texture_extract,
    texture_delight: ba_texture_delight,
    texture_project: ba_texture_project,
    scene_find_mesh: ba_scene_find_mesh,
    scene_views: ba_scene_views,
    camera_fit: ba_camera_fit,
    camera_project: ba_camera_project,
    spatial_clearance_exact: ba_spatial_clearance_exact,
    spatial_overlaps: ba_spatial_overlaps,
    spatial_section: ba_spatial_section,
    image_stats: ba_image_stats,
    image_diff: ba_image_diff,
    visual_diff: ba_visual_diff,
    visual_diff_scenes: ba_visual_diff_scenes,
    scene_find_material: ba_scene_find_material,
    scene_set_pbr: ba_scene_set_pbr,
    scene_clear_lights: ba_scene_clear_lights,
    scene_set_light: ba_scene_set_light,
    scene_light_count: ba_scene_light_count,
    scene_remove_mesh: ba_scene_remove_mesh,
    ext_discover: ba_ext_discover,
    ext_load: ba_ext_load,
    ext_call: ba_ext_call,
    ext_state_get: ba_ext_state_get,
    ext_state_set: ba_ext_state_set,
    ext_eval: ba_ext_eval,
    ext_panel: ba_ext_panel,
    ext_overlay: ba_ext_overlay,
    armature_set_bone_pose: ba_armature_set_bone_pose,
    anim_solve_fullbody_ik: ba_anim_solve_fullbody_ik,
    scene_render_sequence: ba_scene_render_sequence,
    edit_encode_video: ba_edit_encode_video,
    edit_encode_sequence: ba_edit_encode_sequence,
    scene_render_video: ba_scene_render_video,
    scene_render_beats: ba_scene_render_beats,
    scene_liquid: ba_scene_liquid,
    scene_update_mesh: ba_scene_update_mesh,
    mesh_bevel: ba_mesh_bevel,
    mesh_subdivide: ba_mesh_subdivide,
    mesh_extrude: ba_mesh_extrude,
    mesh_solidify: ba_mesh_solidify,
    mesh_smooth_verts: ba_mesh_smooth_verts,
    mesh_recalc_normals: ba_mesh_recalc_normals,
    mesh_merge_by_distance: ba_mesh_merge_by_distance,
    mesh_remesh: ba_mesh_remesh,
    mesh_decimate: ba_mesh_decimate,
    mesh_shrinkwrap: ba_mesh_shrinkwrap,
    mesh_array: ba_mesh_array,
    mesh_mirror_axes: ba_mesh_mirror_axes,
    mesh_add_modifier: ba_mesh_add_modifier,
    mesh_clear_modifiers: ba_mesh_clear_modifiers,
    mesh_set_vertex_group: ba_mesh_set_vertex_group,
    mesh_set_creases: ba_mesh_set_creases,
    mesh_set_sharp_edges: ba_mesh_set_sharp_edges,
    scene_add_light: ba_scene_add_light,
    light_key_energy: ba_light_key_energy,
    light_key_color: ba_light_key_color,
    light_key_temperature: ba_light_key_temperature,
    light_set_spread: ba_light_set_spread,
    light_set_visibility: ba_light_set_visibility,
    scene_world_fog: ba_scene_world_fog,
    scene_world_sky: ba_scene_world_sky,
    scene_world_hdri_ex: ba_scene_world_hdri_ex,
    scene_camera_set_ex: ba_scene_camera_set_ex,
    camera_key_loc: ba_camera_key_loc,
    camera_key_target: ba_camera_key_target,
    camera_key_lens: ba_camera_key_lens,
    camera_key_dof: ba_camera_key_dof,
    camera_set_shutter: ba_camera_set_shutter,
    anim_set_interpolation: ba_anim_set_interpolation,
    object_add_constraint: ba_object_add_constraint,
    object_clear_constraints: ba_object_clear_constraints,
    scene_add_force_field: ba_scene_add_force_field,
    scene_clear_force_fields: ba_scene_clear_force_fields,
    scene_cloth_vgroup: ba_scene_cloth_vgroup,
    scene_cloth_ex: ba_scene_cloth_ex,
    scene_soft_body_vgroup: ba_scene_soft_body_vgroup,
    scene_hair_ex: ba_scene_hair_ex,
    scene_smoke_ex: ba_scene_smoke_ex,
    scene_set_color_config: ba_scene_set_color_config,
    scene_set_glare: ba_scene_set_glare,
    image_apply_glare: ba_image_apply_glare,
    scene_render_exr: ba_scene_render_exr,
    scene_bake_selected: ba_scene_bake_selected,
    scene_import_asset: ba_scene_import_asset,
    scene_export_asset: ba_scene_export_asset,
    scene_open_native: ba_scene_open_native,
    scene_info: ba_scene_info,
    scene_get_frame: ba_scene_get_frame,
    scene_set_frame_range: ba_scene_set_frame_range,
    scene_set_fps: ba_scene_set_fps,
    scene_find_object: ba_scene_find_object,
    scene_objects: ba_scene_objects,
    scene_selected: ba_scene_selected,
    scene_set_selected: ba_scene_set_selected,
    scene_find_collection: ba_scene_find_collection,
    scene_collections: ba_scene_collections,
    collection_name: ba_collection_name,
    collection_objects: ba_collection_objects,
    scene_materials: ba_scene_materials,
    scene_lights: ba_scene_lights,
    scene_cameras: ba_scene_cameras,
    scene_link_asset: ba_scene_link_asset,
    object_name: ba_object_name,
    object_kind: ba_object_kind,
    object_bounds: ba_object_bounds,
    object_get_pos: ba_object_get_pos,
    object_get_rot: ba_object_get_rot,
    object_get_scale: ba_object_get_scale,
    object_move_by: ba_object_move_by,
    object_rotate_by: ba_object_rotate_by,
    object_get_parent: ba_object_get_parent,
    object_unparent: ba_object_unparent,
    object_children: ba_object_children,
    object_duplicate: ba_object_duplicate,
    object_delete: ba_object_delete,
    object_set_hidden: ba_object_set_hidden,
    object_is_hidden: ba_object_is_hidden,
    object_place_on: ba_object_place_on,
    object_align_to: ba_object_align_to,
    object_material_slots: ba_object_material_slots,
    object_modifiers: ba_object_modifiers,
    object_shape_keys: ba_object_shape_keys,
    object_attributes: ba_object_attributes,
    mesh_join: ba_mesh_join,
    mesh_set_modifier_param: ba_mesh_set_modifier_param,
    mesh_remove_modifier: ba_mesh_remove_modifier,
    mesh_apply_modifiers: ba_mesh_apply_modifiers,
    mesh_set_shape_key_name: ba_mesh_set_shape_key_name,
    mesh_key_shape_key_name: ba_mesh_key_shape_key_name,
    material_name: ba_material_name,
    material_set_float: ba_material_set_float,
    material_get_float: ba_material_get_float,
    material_set_color: ba_material_set_color,
    material_get_color: ba_material_get_color,
    light_find: ba_light_find,
    light_name: ba_light_name,
    light_as_object: ba_light_as_object,
    light_get_pos: ba_light_get_pos,
    light_set_pos: ba_light_set_pos,
    light_look_at: ba_light_look_at,
    light_set_energy: ba_light_set_energy,
    light_get_energy: ba_light_get_energy,
    light_set_color: ba_light_set_color,
    light_get_color: ba_light_get_color,
    light_set_temperature: ba_light_set_temperature,
    light_set_shadow: ba_light_set_shadow,
    camera_find: ba_camera_find,
    camera_active: ba_camera_active,
    camera_set_active: ba_camera_set_active,
    camera_add: ba_camera_add,
    camera_name: ba_camera_name,
    camera_as_object: ba_camera_as_object,
    camera_get_pos: ba_camera_get_pos,
    camera_set_pos: ba_camera_set_pos,
    camera_look_at: ba_camera_look_at,
    camera_set_lens: ba_camera_set_lens,
    camera_get_lens: ba_camera_get_lens,
    camera_set_dof: ba_camera_set_dof,
    camera_set_shift: ba_camera_set_shift,
    camera_frame_object: ba_camera_frame_object,
    scene_snow: ba_scene_snow,
    scene_snow_stats: ba_scene_snow_stats,
    scene_snow_contact: ba_scene_snow_contact,
    snow_material: ba_snow_material,
    scene_curves_uv: ba_scene_curves_uv,
    curves_update: ba_curves_update,
    curves_set_attribute: ba_curves_set_attribute,
    scene_curves_shape: ba_scene_curves_shape,
    ext_root: ba_ext_root,
    ext_library: ba_ext_library,
    actor_bind: ba_actor_bind,
    actor_unbind: ba_actor_unbind,
    actor_update: ba_actor_update,
    actor_parts: ba_actor_parts,
    actor_part: ba_actor_part,
    actor_eval: ba_actor_eval,
    actor_channel_set: ba_actor_channel_set,
    actor_channel_keys: ba_actor_channel_keys,
    actor_channel_get: ba_actor_channel_get,
    actor_channel_clear: ba_actor_channel_clear,
    actor_apply: ba_actor_apply,
    actor_bake: ba_actor_bake,
    actor_bake_clear: ba_actor_bake_clear,
    actor_bake_info: ba_actor_bake_info,
    scene_render_ex: ba_scene_render_ex,
    scene_couple_snow_liquid: ba_scene_couple_snow_liquid,
    scene_bake_ex: ba_scene_bake_ex,
    mesh_uv_layers: ba_mesh_uv_layers,
    mesh_uv_add: ba_mesh_uv_add,
    mesh_uv_remove: ba_mesh_uv_remove,
    mesh_uv_set_active: ba_mesh_uv_set_active,
    mesh_uv_smart_project: ba_mesh_uv_smart_project,
    mesh_uv_lightmap_pack: ba_mesh_uv_lightmap_pack,
    mesh_attr_names: ba_mesh_attr_names,
    mesh_attr_add: ba_mesh_attr_add,
    mesh_attr_remove: ba_mesh_attr_remove,
    mesh_attr_set_colors: ba_mesh_attr_set_colors,
    mesh_attr_read_colors: ba_mesh_attr_read_colors,
    object_set_material_slot: ba_object_set_material_slot,
    object_clear_materials: ba_object_clear_materials,
    image_save_ex: ba_image_save_ex,
    image_pack: ba_image_pack,
    scene_save_blend_ex: ba_scene_save_blend_ex,
    scene_export_asset_ex: ba_scene_export_asset_ex,
    scene_purge_orphans: ba_scene_purge_orphans,
    object_poly_count: ba_object_poly_count,
    scene_snow_materialize: ba_scene_snow_materialize,
    scene_snow_bake_maps: ba_scene_snow_bake_maps,
    scene_find_image: ba_scene_find_image,
    host_arg_count: ba_host_arg_count,
    host_arg_get: ba_host_arg_get,
    host_arg_at: ba_host_arg_at,
    scene_set_render_engine: ba_scene_set_render_engine,
    scene_garments: ba_scene_garments,
    scene_garment_stats: ba_scene_garment_stats,
    garment_material: ba_garment_material,
    scene_get_render_settings: crate::ba_scene_get_render_settings,
    scene_set_render_settings: crate::ba_scene_set_render_settings,
    light_link: ba_light_link,
    mesh_read: crate::ba_mesh_read,
    scene_set_view_curves: crate::ba_scene_set_view_curves,
    links_new: crate::ba_links_new,
    links_pose: crate::ba_links_pose,
    links_step: crate::ba_links_step,
    links_read: crate::ba_links_read,
    links_free: crate::ba_links_free,
    scene_set_film_engine: crate::ba_scene_set_film_engine,
    scene_garments_ex: ba_scene_garments_ex,
    scene_hair_groom: crate::ba_scene_hair_groom,
    scene_hair_settle: crate::ba_scene_hair_settle,
    scene_fur_children: crate::ba_scene_fur_children,
    scene_hair_groom_ex: crate::ba_scene_hair_groom_ex,
    scene_hair_settle_ex: crate::ba_scene_hair_settle_ex,
    hair_settle_raw: crate::ba_hair_settle_raw,
    hair_step_raw: crate::ba_hair_step_raw,
    fur_children_raw: crate::ba_fur_children_raw,
    fur_children_raw_free: crate::ba_fur_children_raw_free,
    soft_step_raw: crate::ba_soft_step_raw,
    soft_layer_raw: crate::ba_soft_layer_raw,
    soft_skin_raw: crate::ba_soft_skin_raw,
    scene_snow_look: ba_scene_snow_look,
    set_last_error: crate::ba_set_last_error,
    scene_snow_vertex_contact: ba_scene_snow_vertex_contact,
    scene_snow_apply_contact: ba_scene_snow_apply_contact,
    cloth_settle_raw: crate::ba_cloth_settle_raw,
    cloth_folds_raw: crate::ba_cloth_folds_raw,
    hair_clamp_raw: crate::ba_hair_clamp_raw,
    links_speed: crate::ba_links_speed,
    links_pairs: crate::ba_links_pairs,
    armature_bones: crate::ba_armature_bones,
    armature_bone_matrix: crate::ba_armature_bone_matrix,
    object_parent_bone: crate::ba_object_parent_bone,
    armature_put: crate::ba_armature_put,
    armature_key_bones: crate::ba_armature_key_bones,
    armature_add_ik: crate::ba_armature_add_ik,
    scene_instances: crate::ba_scene_instances,
    scene_instances_trs: crate::ba_scene_instances_trs,
    scene_point_cloud: crate::ba_scene_point_cloud,
    object_set_instance_ids: crate::ba_object_set_instance_ids,
    scene_liquid_ex: crate::ba_scene_liquid_ex,
    object_key_hidden: crate::ba_object_key_hidden,
    collection_new: crate::ba_collection_new,
    collection_link_object: crate::ba_collection_link_object,
    collection_link_child: crate::ba_collection_link_child,
    id_set_property: crate::ba_id_set_property,
};

#[unsafe(no_mangle)]
pub extern "C" fn ba_host_api() -> *const BaHostApi {
    &BA_HOST_API
}

macro_rules! host_api_slots {
    ($($field:ident),* $(,)?) => {
        /// Compile-time proof that every `BaHostApi` slot is covered: destructuring
        /// without `..` fails to compile if a slot is appended or removed.
        #[allow(dead_code)]
        fn host_api_destructure_every_slot(api: BaHostApi) {
            let BaHostApi {
                abi_version: _,
                struct_size: _,
                $($field: _),*
            } = api;
        }

        /// Resolve a `BaHostApi` slot by `"<field>"` or `"ba_<field>"`, plus
        /// `"host_api"` / `"ba_host_api"` and `"host_lookup"` / `"ba_host_lookup"`.
        /// Unknown or empty names return null.
        pub fn host_lookup_by_name(name: &str) -> *const c_void {
            let key = name.strip_prefix("ba_").unwrap_or(name);
            match key {
                "host_api" => ba_host_api as *const c_void,
                "host_lookup" => ba_host_lookup as *const c_void,
                $(
                    stringify!($field) => BA_HOST_API.$field as *const c_void,
                )*
                _ => ptr::null(),
            }
        }

        /// All 350 `BaHostApi` slot field names accepted by `host_lookup_by_name`.
        pub fn host_lookup_names() -> &'static [&'static str] {
            &[$(stringify!($field)),*]
        }

        #[cfg(test)]
        fn host_api_slot_table() -> [(&'static str, *const c_void); 350] {
            [$((stringify!($field), BA_HOST_API.$field as *const c_void)),*]
        }
    };
}

host_api_slots! {
    last_error,
    scene_new,
    scene_open_blend,
    scene_save_blend,
    scene_free,
    scene_add_mesh,
    scene_set_transform,
    scene_export_bsg1,
    geonodes_eval,
    anim_eval_frame,
    scene_primitive,
    scene_rounded_box,
    scene_shading,
    scene_profile,
    scene_modify,
    scene_boolean,
    scene_clearance,
    scene_lint,
    scene_blank,
    scene_import,
    scene_part,
    scene_asset_pose,
    scene_motion,
    scene_uv,
    scene_pose,
    scene_parent,
    scene_material,
    scene_assign,
    scene_texture,
    scene_pbr,
    scene_map,
    scene_uv_scale,
    shader_node_add,
    shader_set_float,
    shader_set_int,
    shader_set_vec,
    shader_set_str,
    shader_set_bool,
    shader_set_image,
    shader_set_ramp,
    shader_link,
    shader_output,
    scene_decal,
    mesh_set_attribute,
    mesh_add_shape_key,
    mesh_set_shape_key,
    mesh_key_shape_key,
    object_set_visibility,
    scene_curves,
    scene_cloth,
    scene_soft_body,
    scene_hair,
    scene_rigid,
    scene_hdri,
    scene_sky,
    scene_atmosphere,
    scene_shot,
    scene_beat,
    scene_light,
    scene_jet,
    scene_rain,
    scene_fluid,
    scene_weather,
    scene_smoke,
    scene_vdb,
    scene_sequence,
    scene_frame,
    scene_render,
    scene_bake,
    scene_render_aovs,
    fluid_create,
    fluid_step_ns,
    fluid_read_mask,
    fluid_free,
    render_bsg1,
    render_bsg1_with_options,
    image_from_rgba8,
    image_from_rgba32f,
    image_load,
    image_save_png,
    image_udim,
    shader_set_image_id,
    scene_map_image,
    mesh_set_uv_named,
    mesh_uv_unwrap,
    texture_extract,
    texture_delight,
    texture_project,
    scene_find_mesh,
    scene_views,
    camera_fit,
    camera_project,
    spatial_clearance_exact,
    spatial_overlaps,
    spatial_section,
    image_stats,
    image_diff,
    visual_diff,
    visual_diff_scenes,
    scene_find_material,
    scene_set_pbr,
    scene_clear_lights,
    scene_set_light,
    scene_light_count,
    scene_remove_mesh,
    ext_discover,
    ext_load,
    ext_call,
    ext_state_get,
    ext_state_set,
    ext_eval,
    ext_panel,
    ext_overlay,
    armature_set_bone_pose,
    anim_solve_fullbody_ik,
    scene_render_sequence,
    edit_encode_video,
    edit_encode_sequence,
    scene_render_video,
    scene_render_beats,
    scene_liquid,
    scene_update_mesh,
    mesh_bevel,
    mesh_subdivide,
    mesh_extrude,
    mesh_solidify,
    mesh_smooth_verts,
    mesh_recalc_normals,
    mesh_merge_by_distance,
    mesh_remesh,
    mesh_decimate,
    mesh_shrinkwrap,
    mesh_array,
    mesh_mirror_axes,
    mesh_add_modifier,
    mesh_clear_modifiers,
    mesh_set_vertex_group,
    mesh_set_creases,
    mesh_set_sharp_edges,
    scene_add_light,
    light_key_energy,
    light_key_color,
    light_key_temperature,
    light_set_spread,
    light_set_visibility,
    scene_world_fog,
    scene_world_sky,
    scene_world_hdri_ex,
    scene_camera_set_ex,
    camera_key_loc,
    camera_key_target,
    camera_key_lens,
    camera_key_dof,
    camera_set_shutter,
    anim_set_interpolation,
    object_add_constraint,
    object_clear_constraints,
    scene_add_force_field,
    scene_clear_force_fields,
    scene_cloth_vgroup,
    scene_cloth_ex,
    scene_soft_body_vgroup,
    scene_hair_ex,
    scene_smoke_ex,
    scene_set_color_config,
    scene_set_glare,
    image_apply_glare,
    scene_render_exr,
    scene_bake_selected,
    scene_import_asset,
    scene_export_asset,
    scene_open_native,
    scene_info,
    scene_get_frame,
    scene_set_frame_range,
    scene_set_fps,
    scene_find_object,
    scene_objects,
    scene_selected,
    scene_set_selected,
    scene_find_collection,
    scene_collections,
    collection_name,
    collection_objects,
    scene_materials,
    scene_lights,
    scene_cameras,
    scene_link_asset,
    object_name,
    object_kind,
    object_bounds,
    object_get_pos,
    object_get_rot,
    object_get_scale,
    object_move_by,
    object_rotate_by,
    object_get_parent,
    object_unparent,
    object_children,
    object_duplicate,
    object_delete,
    object_set_hidden,
    object_is_hidden,
    object_place_on,
    object_align_to,
    object_material_slots,
    object_modifiers,
    object_shape_keys,
    object_attributes,
    mesh_join,
    mesh_set_modifier_param,
    mesh_remove_modifier,
    mesh_apply_modifiers,
    mesh_set_shape_key_name,
    mesh_key_shape_key_name,
    material_name,
    material_set_float,
    material_get_float,
    material_set_color,
    material_get_color,
    light_find,
    light_name,
    light_as_object,
    light_get_pos,
    light_set_pos,
    light_look_at,
    light_set_energy,
    light_get_energy,
    light_set_color,
    light_get_color,
    light_set_temperature,
    light_set_shadow,
    camera_find,
    camera_active,
    camera_set_active,
    camera_add,
    camera_name,
    camera_as_object,
    camera_get_pos,
    camera_set_pos,
    camera_look_at,
    camera_set_lens,
    camera_get_lens,
    camera_set_dof,
    camera_set_shift,
    camera_frame_object,
    scene_snow,
    scene_snow_stats,
    scene_snow_contact,
    snow_material,
    scene_curves_uv,
    curves_update,
    curves_set_attribute,
    scene_curves_shape,
    ext_root,
    ext_library,
    actor_bind,
    actor_unbind,
    actor_update,
    actor_parts,
    actor_part,
    actor_eval,
    actor_channel_set,
    actor_channel_keys,
    actor_channel_get,
    actor_channel_clear,
    actor_apply,
    actor_bake,
    actor_bake_clear,
    actor_bake_info,
    scene_render_ex,
    scene_couple_snow_liquid,
    scene_bake_ex,
    mesh_uv_layers,
    mesh_uv_add,
    mesh_uv_remove,
    mesh_uv_set_active,
    mesh_uv_smart_project,
    mesh_uv_lightmap_pack,
    mesh_attr_names,
    mesh_attr_add,
    mesh_attr_remove,
    mesh_attr_set_colors,
    mesh_attr_read_colors,
    object_set_material_slot,
    object_clear_materials,
    image_save_ex,
    image_pack,
    scene_save_blend_ex,
    scene_export_asset_ex,
    scene_purge_orphans,
    object_poly_count,
    scene_snow_materialize,
    scene_snow_bake_maps,
    scene_find_image,
    host_arg_count,
    host_arg_get,
    host_arg_at,
    scene_set_render_engine,
    scene_garments,
    scene_garment_stats,
    garment_material,
    scene_get_render_settings,
    scene_set_render_settings,
    light_link,
    mesh_read,
    scene_set_view_curves,
    links_new,
    links_pose,
    links_step,
    links_read,
    links_free,
    scene_set_film_engine,
    scene_garments_ex,
    scene_hair_groom,
    scene_hair_settle,
    scene_fur_children,
    scene_hair_groom_ex,
    scene_hair_settle_ex,
    hair_settle_raw,
    hair_step_raw,
    fur_children_raw,
    fur_children_raw_free,
    soft_step_raw,
    soft_layer_raw,
    soft_skin_raw,
    scene_snow_look,
    set_last_error,
    scene_snow_vertex_contact,
    scene_snow_apply_contact,
    cloth_settle_raw,
    cloth_folds_raw,
    hair_clamp_raw,
    links_speed,
    links_pairs,
    armature_bones,
    armature_bone_matrix,
    object_parent_bone,
    armature_put,
    armature_key_bones,
    armature_add_ik,
    scene_instances,
    scene_instances_trs,
    scene_point_cloud,
    object_set_instance_ids,
    scene_liquid_ex,
    object_key_hidden,
    collection_new,
    collection_link_object,
    collection_link_child,
    id_set_property,
}

/// Resolve a `BaHostApi` slot or host callback by UTF-8 name.
///
/// Accepts every `BaHostApi` field as `"<field>"` or `"ba_<field>"`, plus
/// `"host_api"` / `"ba_host_api"` and `"host_lookup"` / `"ba_host_lookup"`.
/// Returns null for null, empty, non-UTF-8 or unknown names.
///
/// # Safety
/// When `name_len > 0`, `name_ptr` must be valid for reads of `name_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_host_lookup(
    name_ptr: *const u8,
    name_len: usize,
) -> *const c_void {
    if name_ptr.is_null() || name_len == 0 {
        return ptr::null();
    }
    let bytes = unsafe { std::slice::from_raw_parts(name_ptr, name_len) };
    let Ok(name) = std::str::from_utf8(bytes) else {
        return ptr::null();
    };
    host_lookup_by_name(name)
}


pub fn clear_last_error() {
    let _ = ERROR.try_with(|e| e.replace(CString::default()));
    crate::failure_site::clear();
}

pub fn last_error_string() -> String {
    // SAFETY: `ba_last_error()` always returns a valid NUL-terminated string on this thread.
    unsafe { CStr::from_ptr(ba_last_error()) }
        .to_string_lossy()
        .into_owned()
}

pub fn normalize_render_device(device: &str) -> std::result::Result<String, String> {
    worker::normalize_device(device).map_err(|(_, msg)| msg)
}

pub fn with_host_context<F, T>(
    base_dir: Option<PathBuf>,
    live_render: Option<&mut F>,
    f: impl FnOnce() -> T,
) -> T
where
    F: FnMut(Arc<ba_scene_graph::Snapshot>, u32, u32, u32, &str) -> anyhow::Result<image::RgbaImage>,
{
    struct DirGuard(Option<PathBuf>);
    impl Drop for DirGuard {
        fn drop(&mut self) {
            let prev = self.0.take();
            let _ = BASE_DIR.try_with(|slot| slot.replace(prev));
        }
    }
    let prev_dir = BASE_DIR
        .try_with(|slot| slot.replace(base_dir))
        .unwrap_or(None);
    let _dir_guard = DirGuard(prev_dir);
    worker::with_live_render(live_render, f)
}

pub use worker::RenderedFrame;

pub fn with_host_context_full<F, T>(
    base_dir: Option<PathBuf>,
    live_render: Option<&mut F>,
    f: impl FnOnce() -> T,
) -> T
where
    F: FnMut(
        Arc<ba_scene_graph::Snapshot>,
        u32,
        u32,
        u32,
        &str,
        bool,
    ) -> anyhow::Result<RenderedFrame>,
{
    struct DirGuard(Option<PathBuf>);
    impl Drop for DirGuard {
        fn drop(&mut self) {
            let prev = self.0.take();
            let _ = BASE_DIR.try_with(|slot| slot.replace(prev));
        }
    }
    let prev_dir = BASE_DIR
        .try_with(|slot| slot.replace(base_dir))
        .unwrap_or(None);
    let _dir_guard = DirGuard(prev_dir);
    worker::with_live_render_full(live_render, f)
}

thread_local! {
    static HOST_ARGS: RefCell<Vec<(String, String)>> = const { RefCell::new(Vec::new()) };
}

/// Bind typed CLI `key=value` arguments for the duration of a hot-loaded Blood
/// script invocation (`ba run script.blood -- key=val`). Never affects the
/// compiled plugin's artifact hash.
pub fn with_host_args<T>(args: Vec<(String, String)>, f: impl FnOnce() -> T) -> T {
    struct ArgsGuard(Vec<(String, String)>);
    impl Drop for ArgsGuard {
        fn drop(&mut self) {
            let prev = std::mem::take(&mut self.0);
            let _ = HOST_ARGS.try_with(|slot| slot.replace(prev));
        }
    }
    let prev = HOST_ARGS
        .try_with(|slot| slot.replace(args))
        .unwrap_or_default();
    let _guard = ArgsGuard(prev);
    f()
}

/// Return the number of CLI arguments bound to the active script invocation.
///
/// # Safety
/// `out_count` must be a valid writable pointer to one `u32`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_host_arg_count(out_count: *mut u32) -> BaStatus {
    boundary(|| {
        let out = pointer(out_count)?;
        let len = HOST_ARGS.try_with(|slot| slot.borrow().len()).unwrap_or(0);
        let count = u32::try_from(len).map_err(|_| invalid("too many host arguments"))?;
        unsafe { out.write(count) };
        Ok(())
    })
}

/// Look up the last CLI argument matching `key` for the active script invocation.
/// Writes `*out_found = 1` and copies UTF-8 bytes into `out_buf` (setting
/// `*out_len` to the required byte length, returning `BA_BUFFER_TOO_SMALL` if
/// `cap < len`), or writes `*out_found = 0` and `*out_len = 0` when absent.
///
/// # Safety
/// `key` must be a valid NUL-terminated UTF-8 string. `out_len` and `out_found`
/// must be valid writable pointers. `out_buf` must be writable for `cap` bytes
/// when `cap > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_host_arg_get(
    key: *const c_char,
    out_buf: *mut u8,
    cap: usize,
    out_len: *mut usize,
    out_found: *mut u32,
) -> BaStatus {
    boundary(|| {
        let key_str = unsafe { text(key)? };
        let out_len = pointer(out_len)?;
        let out_found = pointer(out_found)?;
        let found = HOST_ARGS
            .try_with(|slot| {
                slot.borrow()
                    .iter()
                    .rev()
                    .find(|(k, _)| k == &key_str)
                    .map(|(_, v)| v.clone())
            })
            .ok()
            .flatten();
        let Some(val) = found else {
            unsafe {
                out_len.write(0);
                out_found.write(0);
            }
            return Ok(());
        };
        let bytes = val.as_bytes();
        unsafe {
            out_len.write(bytes.len());
            out_found.write(1);
        }
        if cap < bytes.len() {
            return Err((BaStatus::BufferTooSmall, "host arg buffer too small".into()));
        }
        if !bytes.is_empty() {
            let dst = pointer(out_buf)?;
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst.as_ptr(), bytes.len());
            }
        }
        Ok(())
    })
}

/// Read the `(key, value)` CLI argument at zero-based `index`.
///
/// # Safety
/// `out_key_len` and `out_val_len` must be valid writable pointers. `out_key`
/// and `out_val` must be writable for `key_cap` and `val_cap` bytes respectively
/// when non-zero.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_host_arg_at(
    index: u32,
    out_key: *mut u8,
    key_cap: usize,
    out_key_len: *mut usize,
    out_val: *mut u8,
    val_cap: usize,
    out_val_len: *mut usize,
) -> BaStatus {
    boundary(|| {
        let out_key_len = pointer(out_key_len)?;
        let out_val_len = pointer(out_val_len)?;
        let pair = HOST_ARGS
            .try_with(|slot| slot.borrow().get(index as usize).cloned())
            .ok()
            .flatten()
            .ok_or_else(|| invalid("host arg index out of range"))?;
        let kb = pair.0.as_bytes();
        let vb = pair.1.as_bytes();
        unsafe {
            out_key_len.write(kb.len());
            out_val_len.write(vb.len());
        }
        if key_cap < kb.len() || val_cap < vb.len() {
            return Err((BaStatus::BufferTooSmall, "host arg buffer too small".into()));
        }
        if !kb.is_empty() {
            let dst = pointer(out_key)?;
            unsafe { std::ptr::copy_nonoverlapping(kb.as_ptr(), dst.as_ptr(), kb.len()) };
        }
        if !vb.is_empty() {
            let dst = pointer(out_val)?;
            unsafe { std::ptr::copy_nonoverlapping(vb.as_ptr(), dst.as_ptr(), vb.len()) };
        }
        Ok(())
    })
}

pub type HostBakeFn =
    dyn FnMut(&mut ba_core::dom::NativeEngine, &serde_json::Value) -> anyhow::Result<serde_json::Value>;
pub type HostExportFn =
    dyn FnMut(&mut ba_core::dom::NativeEngine, &serde_json::Value) -> anyhow::Result<serde_json::Value>;

/// The joint's name, the bone that stands for it, and the rotation from the joint's axes to
/// those of the bone.
pub type HostJoint = (String, String, [f32; 4]);

/// What an import added to the document.
pub struct HostImport {
    /// The mesh objects with the names they have in the file.
    pub parts: Vec<(String, ba_core::dom::Handle)>,
    /// The other objects, such as armatures.
    pub others: Vec<ba_core::dom::Handle>,
    /// The joints of armatures where those had axes of their own in the file.
    pub joints: Vec<(ba_core::dom::Handle, Vec<HostJoint>)>,
}

/// Adds the objects of a file to the document, or nothing if it cannot read such files.
pub type HostImportFn =
    dyn FnMut(&mut ba_core::dom::NativeEngine, &Path) -> anyhow::Result<Option<HostImport>>;

thread_local! {
    static HOST_IMPORT_HOOK: Cell<Option<*mut HostImportFn>> = const { Cell::new(None) };
    static HOST_BAKE_HOOK: Cell<Option<*mut HostBakeFn>> = const { Cell::new(None) };
    static HOST_EXPORT_HOOK: Cell<Option<*mut HostExportFn>> = const { Cell::new(None) };
}

struct HostPipelineGuard {
    bake: Option<*mut HostBakeFn>,
    export: Option<*mut HostExportFn>,
    import: Option<*mut HostImportFn>,
}

impl Drop for HostPipelineGuard {
    fn drop(&mut self) {
        let _ = HOST_BAKE_HOOK.try_with(|slot| slot.set(self.bake));
        let _ = HOST_EXPORT_HOOK.try_with(|slot| slot.set(self.export));
        let _ = HOST_IMPORT_HOOK.try_with(|slot| slot.set(self.import));
    }
}

pub fn with_host_pipeline_ops<T>(
    bake: Option<&mut HostBakeFn>,
    export: Option<&mut HostExportFn>,
    import: Option<&mut HostImportFn>,
    f: impl FnOnce() -> T,
) -> T {
    let next_bake = bake.map(|callback| callback as *mut HostBakeFn);
    let next_export = export.map(|callback| callback as *mut HostExportFn);
    let next_import = import.map(|callback| callback as *mut HostImportFn);
    let prev_bake = HOST_BAKE_HOOK.with(|slot| slot.replace(next_bake));
    let prev_export = HOST_EXPORT_HOOK.with(|slot| slot.replace(next_export));
    let prev_import = HOST_IMPORT_HOOK.with(|slot| slot.replace(next_import));
    let _guard = HostPipelineGuard {
        bake: prev_bake,
        export: prev_export,
        import: prev_import,
    };
    f()
}

pub(crate) fn try_host_bake(
    engine: &mut ba_core::dom::NativeEngine,
    params: &serde_json::Value,
) -> Option<anyhow::Result<serde_json::Value>> {
    let hook = HOST_BAKE_HOOK.with(|slot| slot.get())?;
    // SAFETY: `hook` points to a live `&mut HostBakeFn` installed on this thread by
    // `with_host_pipeline_ops`; its RAII guard restores the previous slot when the call ends.
    let callback = unsafe { &mut *hook };
    Some(callback(engine, params))
}

pub(crate) fn try_host_export(
    engine: &mut ba_core::dom::NativeEngine,
    params: &serde_json::Value,
) -> Option<anyhow::Result<serde_json::Value>> {
    let hook = HOST_EXPORT_HOOK.with(|slot| slot.get())?;
    // SAFETY: `hook` points to a live `&mut HostExportFn` installed on this thread by
    // `with_host_pipeline_ops`; its RAII guard restores the previous slot when the call ends.
    let callback = unsafe { &mut *hook };
    Some(callback(engine, params))
}

pub(crate) fn try_host_import(
    engine: &mut ba_core::dom::NativeEngine,
    path: &Path,
) -> anyhow::Result<Option<HostImport>> {
    let Some(hook) = HOST_IMPORT_HOOK.with(|slot| slot.get()) else {
        return Ok(None);
    };
    // SAFETY: `hook` points to a live `&mut HostImportFn` installed on this thread by
    // `with_host_pipeline_ops`; its RAII guard restores the previous slot when the call ends.
    let callback = unsafe { &mut *hook };
    callback(engine, path)
}

#[derive(Clone)]
pub struct LiveCheckpoint {
    doc: Document,
    mesh_digests: HashMap<String, [u8; 32]>,
}

pub struct LiveScene {
    handle: u64,
    mesh_digests: Mutex<HashMap<String, [u8; 32]>>,
}

impl Drop for LiveScene {
    fn drop(&mut self) {
        let _ = remove(&SCENES, self.handle);
    }
}

impl LiveScene {
    pub fn new() -> std::result::Result<Self, String> {
        let handle = insert(
            &SCENES,
            Document {
                live_borrowed: true,
                ..Document::default()
            },
        )
        .map_err(|(_, msg)| msg)?;
        Ok(Self {
            handle,
            mesh_digests: Mutex::new(HashMap::new()),
        })
    }

    pub fn handle(&self) -> u64 {
        self.handle
    }

    pub fn clear_edited(&self) -> std::result::Result<(), String> {
        with(&SCENES, self.handle, |doc| {
            doc.edited = false;
            Ok(())
        })
        .map_err(|(_, msg)| msg)
    }

    pub fn take_edited(&self) -> std::result::Result<bool, String> {
        with(&SCENES, self.handle, |doc| {
            let was = doc.edited;
            doc.edited = false;
            Ok(was)
        })
        .map_err(|(_, msg)| msg)
    }

    pub fn checkpoint(&self) -> std::result::Result<LiveCheckpoint, String> {
        let mesh_digests = self
            .mesh_digests
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        with(&SCENES, self.handle, |doc| {
            Ok(LiveCheckpoint {
                doc: doc.clone(),
                mesh_digests,
            })
        })
        .map_err(|(_, msg)| msg)
    }

    pub fn restore(&self, cp: LiveCheckpoint) -> std::result::Result<(), String> {
        if let Ok(mut g) = self.mesh_digests.lock() {
            *g = cp.mesh_digests;
        }
        with(&SCENES, self.handle, |doc| {
            let mut restored = cp.doc;
            restored.live_borrowed = true;
            *doc = restored;
            Ok(())
        })
        .map_err(|(_, msg)| msg)
    }

    pub fn current_frame(&self) -> std::result::Result<u32, String> {
        with(&SCENES, self.handle, |doc| Ok(doc.film.frame)).map_err(|(_, msg)| msg)
    }

    pub fn set_frame(&self, frame: u32) -> std::result::Result<(), String> {
        with(&SCENES, self.handle, |doc| {
            doc.film.frame = frame;
            Ok(())
        })
        .map_err(|(_, msg)| msg)
    }

    /// Populate this `LiveScene` directly from an in-memory `NativeEngine` document
    /// (without touching disk or rejecting multi-light / rich-shader scenes).
    pub fn sync_from_engine(&self, engine: &NativeEngine) -> std::result::Result<(), String> {
        let blend = engine.document();
        let file_path = engine.file_path();
        let base_dir = Path::new(&file_path)
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));

        let mut next = Document {
            live_borrowed: true,
            ..Document::default()
        };
        next.film.frame = engine.frame().max(0) as u32;

        let active_world = blend
            .ids("SC")
            .next()
            .map(|sc| sc.ptr("world"))
            .unwrap_or(0);
        let worlds: Vec<_> = blend.worlds().collect();
        if let Some(world) = worlds
            .iter()
            .find(|w| w.old == active_world)
            .or_else(|| worlds.first())
            && let Ok(rgb) = scene::world_radiance(blend, world)
            && rgb.iter().all(|v| v.is_finite() && *v >= 0.)
        {
            next.scene.world_color = rgb;
        }

        let mut mat_map = HashMap::new();
        let mut graph_scratch = ba_scene_graph::Scene::default();
        for material in blend.materials() {
            if material.name.is_empty()
                || next.scene.materials.iter().any(|m| m.name == material.name)
            {
                continue;
            }
            let idx = next.scene.materials.len();
            if let Ok(mat_graph) =
                ba_core::blend_bridge::material_graph(blend, &material, &mut graph_scratch, base_dir)
            {
                for value in mat_graph.nodes.values().flat_map(|n| n.params.values()) {
                    if let ba_scene_graph::shader::Value::Array(hash) = value
                        && let Some(bytes) = graph_scratch.resources.bytes(*hash)
                    {
                        next.textures
                            .arrays
                            .entry(*hash)
                            .or_insert_with(|| bytes.to_vec());
                    }
                }
                next.textures.graphs.insert(idx, mat_graph);
            }
            next.scene.materials.push(Shader {
                name: material.name.clone(),
                base_color: material.base_color,
                roughness: material.roughness.clamp(0., 1.),
                metallic: material.metallic.clamp(0., 1.),
                bump_strength: 0.,
                ..Default::default()
            });
            mat_map.insert(material.old, idx);
        }
        for (k, v) in graph_scratch.assets.0 {
            next.textures.assets.0.entry(k).or_insert(v);
        }

        let meshes: HashMap<u64, _> = blend
            .meshes()
            .filter_map(|m| m.ok().map(|mesh| (mesh.old, mesh)))
            .collect();
        let cameras: HashMap<u64, _> = blend.cameras().map(|c| (c.old, c)).collect();
        let lights: HashMap<u64, _> = blend.lights().map(|l| (l.old, l)).collect();
        let active_cam_ptr = blend
            .ids("SC")
            .next()
            .map(|sc| sc.ptr("camera"))
            .unwrap_or(0);

        for object in blend.objects() {
            if !object.visible {
                continue;
            }
            match object.ty {
                ObjectType::Mesh => {
                    if object.name.is_empty()
                        || matches!(object.name.as_str(), "Camera" | "Light")
                        || next.scene.meshes.iter().any(|m| m.name == object.name)
                    {
                        continue;
                    }
                    let Some(mesh) = meshes.get(&object.data) else {
                        continue;
                    };
                    if mesh.face_count() == 0 {
                        continue;
                    }
                    let Ok(geometry) = scene::import_geometry(
                        blend,
                        &object,
                        mesh,
                        &mat_map,
                        &next.scene.materials,
                    ) else {
                        continue;
                    };
                    let Ok(transform) = scene::transform_from_blend_matrix(object.matrix_world)
                    else {
                        continue;
                    };
                    let id = next.scene.meshes.len() as u32;
                    next.film.smooth.insert(id, model::AUTO);
                    next.scene.meshes.push(MeshObject {
                        name: object.name,
                        transform,
                        geometry,
                    });
                }
                ObjectType::Camera => {
                    if active_cam_ptr != 0 && object.old != active_cam_ptr {
                        continue;
                    }
                    if let Some(cam) = cameras.get(&object.data)
                        && let Ok(transform) =
                            scene::transform_from_blend_matrix(object.matrix_world)
                    {
                        next.scene.camera = transform;
                        if cam.lens.is_finite() && cam.lens > 0. {
                            next.scene.lens = cam.lens;
                        }
                        if cam.use_dof
                            && cam.focus_distance.is_finite()
                            && cam.focus_distance > 0.
                            && cam.aperture_fstop.is_finite()
                            && cam.aperture_fstop > 0.
                        {
                            next.film
                                .camera_tracks
                                .dof
                                .insert(next.film.frame, [cam.focus_distance, cam.aperture_fstop]);
                        }
                    }
                }
                ObjectType::Light => {
                    let Some(data) = lights.get(&object.data) else {
                        continue;
                    };
                    let Ok(pose) = scene::transform_from_blend_matrix(object.matrix_world) else {
                        continue;
                    };
                    let kind = match data.ty {
                        LightType::Point | LightType::Other(_) => 1,
                        LightType::Sun => 2,
                        LightType::Spot => 3,
                        LightType::Area => 4,
                    };
                    let forward = scene::mat4_from_transform(&pose)
                        .map(|m| -m.z_axis.truncate())
                        .unwrap_or(Vec3::NEG_Z);
                    let eye = pose.location;
                    let target = (Vec3::from(eye) + forward).to_array();
                    let light_size = match data.ty {
                        LightType::Sun => data.sun_angle.clamp(0., std::f32::consts::PI),
                        LightType::Area => data.area_size.max(0.01),
                        LightType::Point | LightType::Spot | LightType::Other(_) => {
                            data.radius.max(0.)
                        }
                    };
                    let lamp = BaLight {
                        kind,
                        eye,
                        target,
                        rgb: data.color.map(|c| c.max(0.)),
                        energy: data.energy.max(0.),
                        size: light_size,
                        kelvin: 0.,
                        angle: data.spot_size.clamp(0.01, std::f32::consts::PI),
                        blend: data.spot_blend.clamp(0., 1.),
                    };
                    if next.film.lights.is_empty() {
                        next.scene.light = pose.clone();
                        next.scene.light_color = lamp.rgb;
                        next.scene.energy = lamp.energy;
                    }
                    next.film.lights.push((pose, lamp));
                }
                _ => {}
            }
        }

        if let Ok(mut g) = self.mesh_digests.lock() {
            g.clear();
        }
        with(&SCENES, self.handle, |doc| {
            *doc = next;
            Ok(())
        })
        .map_err(|(_, msg)| msg)
    }

    /// Synchronize the live scene state into the warm daemon's in-memory `NativeEngine`
    /// inside an atomic `engine.transaction(...)` (zero disk writes).
    pub fn sync_to_engine(&self, engine: &mut NativeEngine) -> std::result::Result<(), String> {
        let (
            frame,
            sampled_meshes,
            materials,
            mat_graphs,
            lights,
            cam_pose,
            cam_optics,
            cam_ex,
            world_rgb,
            beats,
            ext_states,
        ) =
            with(&SCENES, self.handle, |doc| {
                let frame = doc.film.frame;
                let sample = doc.film.sample(&doc.scene, frame)?;
                let mut visible_meshes = Vec::new();
                for (idx, m) in sample.scene.meshes.iter().enumerate() {
                    if doc.film.hidden.contains(&(idx as u32)) {
                        continue;
                    }
                    let smooth = doc.film.smooth.contains_key(&(idx as u32)) || idx >= doc.scene.meshes.len();
                    visible_meshes.push((m.clone(), smooth));
                }
                let cam_pose = doc
                    .film
                    .camera_at(frame, frame as f64)
                    .unwrap_or_else(|| sample.scene.camera.clone());
                let cam_optics = doc.film.camera_optics(frame, sample.scene.lens);
                let cam_ex = doc.film.camera_ex;
                Ok((
                    frame,
                    visible_meshes,
                    sample.scene.materials.clone(),
                    doc.textures.graphs.clone(),
                    doc.film.lights.clone(),
                    cam_pose,
                    cam_optics,
                    cam_ex,
                    sample.scene.world_color,
                    doc.film.beats.clone(),
                    doc.ext_states.clone(),
                ))
            })
            .map_err(|(_, msg)| msg)?;

        engine
            .transaction(|eng| {
                eng.defer_evaluation(|eng| {
                eng.frame_set(i32::try_from(frame).unwrap_or(i32::MAX))?;

                // 1. Materials
                let mut mat_handles = Vec::with_capacity(materials.len());
                for (idx, shader) in materials.iter().enumerate() {
                    let safe_name = truncate_id_name(eng, &shader.name, "Material");
                    let mat_h = match eng.find(Kind::Material, &safe_name) {
                        Ok(h) => h,
                        Err(_) => eng.create(Kind::Material, &safe_name)?,
                    };
                    sync_material_nodes(eng, mat_h, shader, mat_graphs.get(&idx))?;
                    mat_handles.push(mat_h);
                }

                // 2. Remove stale MESH / LIGHT objects not in current visible set
                let wanted_meshes: HashSet<String> = sampled_meshes
                    .iter()
                    .map(|(m, _)| truncate_id_name(eng, &m.name, "Mesh"))
                    .collect();
                let wanted_lights: HashSet<String> = (0..lights.len())
                    .map(|i| format!("BaLight.{i}"))
                    .collect();

                for obj_h in eng.items(Kind::Object) {
                    let Ok(obj_name) = eng.value(obj_h).map(|v| v.id_name().to_owned()) else {
                        continue;
                    };
                    let obj_ty = eng
                        .get_json(obj_h, "type")
                        .ok()
                        .and_then(|v| v.as_str().map(str::to_owned))
                        .unwrap_or_default();
                    match obj_ty.as_str() {
                        "MESH" if !wanted_meshes.contains(&obj_name) => {
                            let data_h = eng.ptr(obj_h, "data").ok().flatten();
                            let _ = eng.remove(obj_h);
                            if let Some(d) = data_h {
                                let _ = eng.remove(d);
                            }
                        }
                        "LIGHT" if !wanted_lights.contains(&obj_name) => {
                            let data_h = eng.ptr(obj_h, "data").ok().flatten();
                            let _ = eng.remove(obj_h);
                            if let Some(d) = data_h {
                                let _ = eng.remove(d);
                            }
                        }
                        _ => {}
                    }
                }

                let mut prev_digests = self
                    .mesh_digests
                    .lock()
                    .map(|g| g.clone())
                    .unwrap_or_default();
                prev_digests.retain(|k, _| wanted_meshes.contains(k));

                // 3. Upsert visible meshes (skipping geometry upload when unchanged!)
                for (mesh_obj, smooth) in &sampled_meshes {
                    let safe_name = truncate_id_name(eng, &mesh_obj.name, "Mesh");
                    let g_digest = mesh_geometry_digest(&mesh_obj.geometry, *smooth);
                    let mut existed = false;
                    let (obj_h, mesh_h) = match eng.find(Kind::Object, &safe_name) {
                        Ok(existing)
                            if eng
                                .get_json(existing, "type")
                                .ok()
                                .and_then(|v| v.as_str().map(str::to_owned))
                                .as_deref()
                                == Some("MESH") =>
                        {
                            let mh = match eng.ptr(existing, "data")? {
                                Some(d) => {
                                    existed = true;
                                    d
                                }
                                None => {
                                    let d = eng.create(Kind::Mesh, &safe_name)?;
                                    eng.set_ptr(existing, "data", Some(d))?;
                                    d
                                }
                            };
                            (existing, mh)
                        }
                        _ => {
                            let d = eng.create(Kind::Mesh, &safe_name)?;
                            let o = eng.create_object(&safe_name, Some(d))?;
                            (o, d)
                        }
                    };

                    if !existed || prev_digests.get(&safe_name) != Some(&g_digest) {
                        eng.clear_materials(mesh_h)?;
                        let mut slot_remap: HashMap<i32, i32> = HashMap::new();
                        let mut next_slot = 0i32;
                        let mut face_slots =
                            Vec::with_capacity(mesh_obj.geometry.material_indices.len());
                        for &mat_idx in &mesh_obj.geometry.material_indices {
                            if let Some(&mat_h) = mat_handles.get(mat_idx.max(0) as usize) {
                                let slot = match slot_remap.get(&mat_idx) {
                                    Some(&s) => s,
                                    None => {
                                        eng.append_material(mesh_h, mat_h)?;
                                        let s = next_slot;
                                        next_slot += 1;
                                        slot_remap.insert(mat_idx, s);
                                        s
                                    }
                                };
                                face_slots.push(slot);
                            } else {
                                face_slots.push(0);
                            }
                        }

                        let face_count = mesh_obj.geometry.face_offsets.len().saturating_sub(1);
                        let sharp_face = vec![!*smooth; face_count];
                        eng.mesh_replace(
                            mesh_h,
                            &MeshGeometry {
                                positions: mesh_obj.geometry.positions.clone(),
                                edges: Vec::new(),
                                face_offsets: mesh_obj.geometry.face_offsets.clone(),
                                corner_verts: mesh_obj.geometry.corner_verts.clone(),
                                uvs: mesh_obj.geometry.uvs.clone(),
                                material_indices: if next_slot > 0 { face_slots } else { Vec::new() },
                                sharp_face,
                                sharp_edge: Vec::new(),
                            },
                        )?;
                        prev_digests.insert(safe_name, g_digest);
                    }
                    eng.set_vec(obj_h, "location", &mesh_obj.transform.location)?;
                    eng.set_vec(obj_h, "rotation_euler", &mesh_obj.transform.rotation)?;
                    eng.set_vec(obj_h, "scale", &mesh_obj.transform.scale)?;
                }
                if let Ok(mut guard) = self.mesh_digests.lock() {
                    *guard = prev_digests;
                }

                // 4. Upsert lights
                for (i, (pose, lamp)) in lights.iter().enumerate() {
                    let lname = format!("BaLight.{i}");
                    let (obj_h, light_h) = match eng.find(Kind::Object, &lname) {
                        Ok(existing) => {
                            let lh = match eng.ptr(existing, "data")? {
                                Some(d) => d,
                                None => {
                                    let d = eng.create(Kind::Light, &lname)?;
                                    eng.set_ptr(existing, "data", Some(d))?;
                                    d
                                }
                            };
                            (existing, lh)
                        }
                        Err(_) => {
                            let d = eng.create(Kind::Light, &lname)?;
                            let o = eng.create_object(&lname, Some(d))?;
                            (o, d)
                        }
                    };
                    let kind_str = match lamp.kind {
                        2 => "SUN",
                        3 => "SPOT",
                        4 => "AREA",
                        _ => "POINT",
                    };
                    let _ = eng.set_json(light_h, "type", json!(kind_str));
                    let _ = eng.set_vec(light_h, "color", &lamp.rgb);
                    let _ = eng.set_f64(light_h, "energy", f64::from(lamp.energy));
                    match lamp.kind {
                        2 => {
                            let _ = eng.set_f64(light_h, "angle", f64::from(lamp.size));
                        }
                        3 => {
                            let _ = eng.set_f64(light_h, "shadow_soft_size", f64::from(lamp.size));
                            let _ = eng.set_f64(light_h, "spot_size", f64::from(lamp.angle));
                            let _ = eng.set_f64(light_h, "spot_blend", f64::from(lamp.blend));
                        }
                        4 => {
                            let _ = eng.set_f64(light_h, "size", f64::from(lamp.size));
                        }
                        _ => {
                            let _ = eng.set_f64(light_h, "shadow_soft_size", f64::from(lamp.size));
                        }
                    }
                    eng.set_vec(obj_h, "location", &pose.location)?;
                    eng.set_vec(obj_h, "rotation_euler", &pose.rotation)?;
                    eng.set_vec(obj_h, "scale", &[1., 1., 1.])?;
                }

                // 5. Upsert active Camera
                let scene_h = eng.active_scene()?;
                let (cam_obj, cam_data) = match eng.ptr(scene_h, "camera")? {
                    Some(obj) => {
                        let cd = match eng.ptr(obj, "data")? {
                            Some(d) => d,
                            None => {
                                let d = eng.create(Kind::Camera, "Camera")?;
                                eng.set_ptr(obj, "data", Some(d))?;
                                d
                            }
                        };
                        (obj, cd)
                    }
                    None => {
                        let d = eng.create(Kind::Camera, "Camera")?;
                        let o = eng.create_object("Camera", Some(d))?;
                        eng.set_ptr(scene_h, "camera", Some(o))?;
                        (o, d)
                    }
                };
                eng.set_vec(cam_obj, "location", &cam_pose.location)?;
                eng.set_vec(cam_obj, "rotation_euler", &cam_pose.rotation)?;
                eng.set_vec(cam_obj, "scale", &[1., 1., 1.])?;
                let (cam_lens_mm, cam_focus_m, cam_fstop) = cam_optics;
                let _ = eng.set_f64(cam_data, "lens", f64::from(cam_lens_mm.max(1.0_f32)));
                let use_dof = cam_focus_m > 0. && cam_fstop > 0.;
                if use_dof {
                    // Populate valid DOF optics before enabling `dof.use_dof`:
                    // factory and freshly created `Camera` datablocks leave
                    // `dof.aperture_ratio` at 0.0, which `blend_bridge::camera`
                    // rejects when `use_dof` is true.
                    let _ = eng.set_f64(cam_data, "dof.focus_distance", f64::from(cam_focus_m));
                    let _ = eng.set_f64(cam_data, "dof.aperture_fstop", f64::from(cam_fstop));
                    let ratio = cam_ex
                        .and_then(|ex| (ex.aperture_ratio > 0.0).then_some(ex.aperture_ratio))
                        .unwrap_or_else(|| {
                            let cur = eng
                                .get_json(cam_data, "dof.aperture_ratio")
                                .ok()
                                .and_then(|v| v.as_f64())
                                .unwrap_or(0.0) as f32;
                            if cur.is_finite() && cur >= 0.01 {
                                cur
                            } else {
                                1.0
                            }
                        });
                    let _ = eng.set_f64(cam_data, "dof.aperture_ratio", f64::from(ratio.max(0.01)));
                    if let Some(ex) = cam_ex {
                        let blades = match ex.blades {
                            0 => 0,
                            b => b.clamp(3, 16) as i32,
                        };
                        let _ = eng.set_i32(cam_data, "dof.aperture_blades", blades);
                        let _ = eng.set_f64(
                            cam_data,
                            "dof.aperture_rotation",
                            f64::from(
                                ex.blade_rotation
                                    .clamp(-std::f32::consts::PI, std::f32::consts::PI),
                            ),
                        );
                    }
                }
                let _ = eng.set_bool(cam_data, "dof.use_dof", use_dof);

                // 6. World radiance & timeline beat markers
                if let Ok(Some(world_h)) = eng.ptr(scene_h, "world") {
                    let _ = eng.set_vec(world_h, "color", &world_rgb);
                    if eng.enable_world_nodes(world_h).is_ok()
                        && let Ok(Some(tree)) = eng.node_tree(world_h)
                    {
                        for node in eng.nodes(tree).unwrap_or_default() {
                            if eng
                                .value(node)
                                .is_ok_and(|v| v.string("idname") == "ShaderNodeBackground")
                                && let Ok(sock) = eng.find_socket(node, "Color")
                            {
                                let _ = eng.set_socket_color(
                                    sock,
                                    [world_rgb[0], world_rgb[1], world_rgb[2], 1.0],
                                );
                            }
                        }
                    }
                }

                if !beats.is_empty() {
                    let _ = eng.timeline_markers_clear(scene_h);
                    for (&f, label) in &beats {
                        let _ = eng.timeline_marker_new(
                            scene_h,
                            &truncate_id_name(eng, label, "Beat"),
                            i32::try_from(f).unwrap_or(i32::MAX),
                        );
                    }
                }

                // 7. Persist generic binary extension state_slots into NativeEngine IDProperties
                for ((entity, slot_id), raw_bytes) in &ext_states {
                    let target_h = if entity.is_empty() {
                        scene_h
                    } else {
                        eng.find(Kind::Object, entity).unwrap_or(scene_h)
                    };
                    let key = ext_state_idprop_key(slot_id);
                    eng.idprop_set_bytes(target_h, &key, raw_bytes)?;
                }

                Ok(())
                })
            })
            .map_err(|e| e.to_string())
    }

    pub fn qa_summary(&self) -> std::result::Result<JsonValue, String> {
        with(&SCENES, self.handle, |doc| {
            let frame = doc.film.frame;
            let sample = doc.film.sample(&doc.scene, frame)?;
            let mut mesh_count = 0usize;
            let mut vertex_count = 0usize;
            let mut triangle_count = 0usize;
            let mut lo = Vec3::MAX;
            let mut hi = Vec3::MIN;
            for (idx, m) in sample.scene.meshes.iter().enumerate() {
                if doc.film.hidden.contains(&(idx as u32)) {
                    continue;
                }
                mesh_count += 1;
                vertex_count += m.geometry.positions.len();
                for w in m.geometry.face_offsets.windows(2) {
                    let corners = (w[1] - w[0]).max(0) as usize;
                    triangle_count += corners.saturating_sub(2);
                }
                let mat = scene::mat4_from_transform(&m.transform).unwrap_or(Mat4::IDENTITY);
                for &p in &m.geometry.positions {
                    let wp = mat.transform_point3(Vec3::from(p));
                    if wp.is_finite() {
                        lo = lo.min(wp);
                        hi = hi.max(wp);
                    }
                }
            }
            let bounds = if mesh_count > 0 && lo.is_finite() && hi.is_finite() {
                json!({
                    "min": lo.to_array(),
                    "max": hi.to_array(),
                    "size": (hi - lo).to_array(),
                })
            } else {
                JsonValue::Null
            };
            Ok(json!({
                "frame": frame,
                "meshes": mesh_count,
                "vertices": vertex_count,
                "triangles": triangle_count,
                "materials": sample.scene.materials.len(),
                "lights": doc.film.lights.len(),
                "shots": doc.film.shots.len(),
                "fluid_sources": doc.film.liquids.len(),
                "snow_sources": doc.film.snow.len(),
                "garment_sources": doc.film.garments.len(),
                "smoke_sources": doc.film.smoke.len(),
                "assets": doc.film.assets.len(),
                "bounds": bounds,
            }))
        })
        .map_err(|(_, msg)| msg)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_views(
        &self,
        preset: &str,
        width: u32,
        height: u32,
        samples: u32,
        columns: u32,
        device: &str,
        frame: u32,
        rulers: bool,
        steps: u32,
        targets: &[String],
        out_png: &Path,
    ) -> std::result::Result<(), String> {
        let mut target_ids = Vec::with_capacity(targets.len());
        for name in targets {
            let cname = CString::new(name.as_str()).map_err(|_| "NUL in target name".to_owned())?;
            let mut id = 0u32;
            // SAFETY: valid CString and writable u32 output.
            let st = unsafe { ba_scene_find_mesh(self.handle, cname.as_ptr(), &mut id) };
            if st != BaStatus::Ok {
                return Err(format!("target '{name}': {}", last_error_string()));
            }
            target_ids.push(id);
        }
        let film = BaFilm {
            width,
            height,
            samples,
            columns,
            shutter: 0.0,
        };
        let c_dev = CString::new(device).map_err(|_| "NUL in device".to_owned())?;
        let c_preset = CString::new(preset).map_err(|_| "NUL in views preset".to_owned())?;
        let c_png = CString::new(out_png.to_string_lossy().as_bytes())
            .map_err(|_| "NUL in output path".to_owned())?;
        // SAFETY: all pointers and slices remain valid for this synchronous call.
        let st = unsafe {
            ba_scene_views(
                self.handle,
                &film,
                c_dev.as_ptr(),
                frame,
                c_preset.as_ptr(),
                target_ids.as_ptr(),
                target_ids.len(),
                u32::from(rulers),
                steps,
                c_png.as_ptr(),
            )
        };
        if st != BaStatus::Ok {
            return Err(last_error_string());
        }
        Ok(())
    }

    pub fn render_still(
        &self,
        width: u32,
        height: u32,
        samples: u32,
        device: &str,
        frame: u32,
        out_png: &Path,
    ) -> std::result::Result<(), String> {
        let film = BaFilm {
            width,
            height,
            samples,
            columns: 0,
            shutter: 0.0,
        };
        let c_dev = CString::new(device).map_err(|_| "NUL in device".to_owned())?;
        let c_png = CString::new(out_png.to_string_lossy().as_bytes())
            .map_err(|_| "NUL in output path".to_owned())?;
        let frames = [frame];
        // SAFETY: pointers and 1-element frame array are valid for this synchronous call.
        let st = unsafe {
            ba_scene_render(
                self.handle,
                &film,
                c_dev.as_ptr(),
                frames.as_ptr(),
                1,
                c_png.as_ptr(),
            )
        };
        if st != BaStatus::Ok {
            return Err(last_error_string());
        }
        Ok(())
    }
}

fn mesh_geometry_digest(g: &ba_blend::writer::Geometry, smooth: bool) -> [u8; 32] {
    let mut payload = Vec::with_capacity(
        g.positions.len() * 12
            + g.corner_verts.len() * 4
            + g.face_offsets.len() * 4
            + g.uvs.len() * 8
            + g.material_indices.len() * 4
            + 32,
    );
    payload.push(u8::from(smooth));
    for n in [
        g.positions.len(),
        g.corner_verts.len(),
        g.face_offsets.len(),
        g.uvs.len(),
        g.material_indices.len(),
    ] {
        payload.extend_from_slice(&(n as u64).to_le_bytes());
    }
    for p in &g.positions {
        for c in p {
            payload.extend_from_slice(&c.to_bits().to_le_bytes());
        }
    }
    for &v in &g.corner_verts {
        payload.extend_from_slice(&v.to_le_bytes());
    }
    for &o in &g.face_offsets {
        payload.extend_from_slice(&o.to_le_bytes());
    }
    for uv in &g.uvs {
        for c in uv {
            payload.extend_from_slice(&c.to_bits().to_le_bytes());
        }
    }
    for &m in &g.material_indices {
        payload.extend_from_slice(&m.to_le_bytes());
    }
    ba_scene_graph::wire::slab_hash(13, 1, 1, payload.len() as u64, &payload)
}

fn truncate_id_name(engine: &NativeEngine, name: &str, fallback: &str) -> String {
    let dna = engine.document().dna();
    let limit = dna
        .find("ID")
        .and_then(|id| dna.field(id, "name"))
        .map_or(63, |field| field.size.saturating_sub(3));
    let mut out: String = name.chars().filter(|c| *c != '\0').collect();
    while out.len() > limit {
        out.pop();
    }
    if out.is_empty() {
        out.push_str(fallback);
    }
    out
}

fn sync_material_nodes(
    engine: &mut NativeEngine,
    mat_h: Handle,
    shader: &Shader,
    mat_graph: Option<&ba_scene_graph::MaterialGraph>,
) -> DomResult<()> {
    engine.enable_nodes(mat_h)?;
    let Some(tree) = engine.node_tree(mat_h)? else {
        return Ok(());
    };
    let Some(bsdf) = engine.nodes(tree)?.into_iter().find(|&n| {
        engine
            .value(n)
            .is_ok_and(|v| v.string("idname") == "ShaderNodeBsdfPrincipled")
    }) else {
        return Ok(());
    };

    let mut base_color = shader.base_color;
    let mut metallic = shader.metallic;
    let mut roughness = shader.roughness;
    let mut transmission = shader.transmission;
    let mut emission_color = shader.emission_color;
    let mut emission_strength = shader.emission_strength;
    let mut ior = 1.5f32;
    let mut coat = 0.0f32;

    if let Some(g) = mat_graph
        && let Some(node) = g.nodes.get(&1)
        && node.ty == "principled_bsdf"
    {
        use ba_scene_graph::shader::Value as Sv;
        if let Some(Sv::F3([r, gr, b])) = node.params.get("base_color") {
            base_color = [*r, *gr, *b, 1.0];
        }
        if let Some(Sv::F32(v)) = node.params.get("metallic") {
            metallic = *v;
        }
        if let Some(Sv::F32(v)) = node.params.get("roughness") {
            roughness = *v;
        }
        if let Some(Sv::F32(v)) = node.params.get("transmission") {
            transmission = *v;
        }
        if let Some(Sv::F3(rgb)) = node.params.get("emission_color") {
            emission_color = *rgb;
        }
        if let Some(Sv::F32(v)) = node.params.get("emission_strength") {
            emission_strength = *v;
        }
        if let Some(Sv::F32(v)) = node.params.get("ior") {
            ior = *v;
        }
        if let Some(Sv::F32(v)) = node.params.get("coat") {
            coat = *v;
        }
    }

    if let Ok(sock) = engine.find_socket(bsdf, "Base Color") {
        let _ = engine.set_socket_color(sock, base_color.map(|c| c.clamp(0., 1.)));
    }
    for (label, val) in [
        ("Metallic", metallic.clamp(0., 1.)),
        ("Roughness", roughness.clamp(0., 1.)),
        ("IOR", ior.max(1.0)),
        ("Transmission Weight", transmission.clamp(0., 1.)),
        ("Coat Weight", coat.clamp(0., 1.)),
        ("Emission Strength", emission_strength.max(0.)),
    ] {
        if let Ok(sock) = engine.find_socket(bsdf, label) {
            let _ = engine.set_socket_float(sock, val);
        }
    }
    if let Ok(sock) = engine.find_socket(bsdf, "Emission Color") {
        let _ = engine.set_socket_color(
            sock,
            [
                emission_color[0].max(0.),
                emission_color[1].max(0.),
                emission_color[2].max(0.),
                1.0,
            ],
        );
    }
    Ok(())
}



#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_lookup_resolves_every_vtable_slot_and_gpu_hooks() {
        let table = host_api_slot_table();
        assert_eq!(table.len(), 350);
        assert_eq!(host_lookup_names().len(), 350);
        for (name, expected) in table {
            assert!(!expected.is_null(), "slot {name} is null");
            assert_eq!(
                host_lookup_by_name(name),
                expected,
                "bare lookup mismatch for {name}"
            );
            let prefixed = format!("ba_{name}");
            assert_eq!(
                host_lookup_by_name(&prefixed),
                expected,
                "prefixed lookup mismatch for {name}"
            );
            assert_eq!(
                unsafe { ba_host_lookup(name.as_ptr(), name.len()) },
                expected,
                "raw bare lookup mismatch for {name}"
            );
            assert_eq!(
                unsafe { ba_host_lookup(prefixed.as_ptr(), prefixed.len()) },
                expected,
                "raw prefixed lookup mismatch for {name}"
            );
        }

        for alias in ["host_api", "ba_host_api"] {
            assert_eq!(
                host_lookup_by_name(alias),
                ba_host_api as *const c_void,
                "alias mismatch for {alias}"
            );
        }
        for alias in ["host_lookup", "ba_host_lookup"] {
            assert_eq!(
                host_lookup_by_name(alias),
                ba_host_lookup as *const c_void,
                "alias mismatch for {alias}"
            );
        }

        let gpu_hooks = [
            "scene_garments",
            "scene_garments_ex",
            "garment_material",
            "hair_settle_raw",
            "hair_step_raw",
            "fur_children_raw",
            "soft_layer_raw",
            "soft_skin_raw",
            "soft_step_raw",
            "ba_links_new",
            "ba_links_pose",
            "ba_links_step",
            "ba_links_read",
            "ba_links_free",
            "links_speed",
            "links_pairs",
            "cloth_settle_raw",
            "cloth_folds_raw",
            "hair_clamp_raw",
            "armature_bones",
            "armature_bone_matrix",
            "object_parent_bone",
            "armature_put",
            "armature_key_bones",
            "armature_add_ik",
            "scene_instances",
            "scene_instances_trs",
            "scene_point_cloud",
            "object_set_instance_ids",
            "scene_snow",
            "scene_fluid",
            "scene_rigid",
        ];
        for name in gpu_hooks {
            let bare = name.strip_prefix("ba_").unwrap_or(name);
            let resolved = host_lookup_by_name(name);
            assert!(!resolved.is_null(), "GPU hook {name} did not resolve");
            assert_eq!(
                host_lookup_by_name(bare),
                resolved,
                "bare GPU lookup mismatch for {name}"
            );
            assert_eq!(
                host_lookup_by_name(&format!("ba_{bare}")),
                resolved,
                "prefixed GPU lookup mismatch for {name}"
            );
        }

        assert!(host_lookup_by_name("no_such_slot").is_null());
        assert!(host_lookup_by_name("ba_no_such_slot").is_null());
        assert!(host_lookup_by_name("").is_null());
        let empty: [u8; 0] = [];
        assert_eq!(unsafe { ba_host_lookup(ptr::null(), 4) }, ptr::null());
        assert_eq!(unsafe { ba_host_lookup(ptr::null(), 0) }, ptr::null());
        assert_eq!(unsafe { ba_host_lookup(empty.as_ptr(), 0) }, ptr::null());
        let invalid_utf8 = [0xffu8, 0xfe, 0x80];
        assert_eq!(
            unsafe { ba_host_lookup(invalid_utf8.as_ptr(), invalid_utf8.len()) },
            ptr::null()
        );
    }

    #[test]
    fn host_api_vtable_covers_every_symbol_and_protects_live_scene() {
        let api = unsafe { &*ba_host_api() };
        assert_eq!(api.abi_version, BA_HOST_ABI_VERSION);
        assert_eq!(api.struct_size as usize, size_of::<BaHostApi>());
        // 8-byte header (abi_version + struct_size) + 350 function pointers.
        assert_eq!(
            size_of::<BaHostApi>(),
            8 + 350 * size_of::<usize>(),
            "BaHostApi field count drifted from baku.h"
        );

        let live = LiveScene::new().unwrap();
        let h = live.handle();
        // Borrowed host scene cannot be freed by user plugin code.
        assert_eq!(unsafe { (api.scene_free)(h) }, BaStatus::InvalidHandle);

        let mut box_id = 0u32;
        assert_eq!(
            unsafe { (api.scene_primitive)(h, c"Pedestal".as_ptr(), 0, 2.0, 2.0, 1.0, 0, &mut box_id) },
            BaStatus::Ok
        );
        let cp = live.checkpoint().unwrap();

        // Mutate and add another mesh + light, then rollback atomically.
        let mut extra_id = 0u32;
        assert_eq!(
            unsafe { (api.scene_primitive)(h, c"Rogue".as_ptr(), 0, 1.0, 1.0, 1.0, 0, &mut extra_id) },
            BaStatus::Ok
        );
        live.restore(cp).unwrap();

        let mut lookup = 0u32;
        assert_eq!(
            unsafe { (api.scene_find_mesh)(h, c"Pedestal".as_ptr(), &mut lookup) },
            BaStatus::Ok
        );
        assert_eq!(lookup, box_id);
        assert_ne!(
            unsafe { (api.scene_find_mesh)(h, c"Rogue".as_ptr(), &mut lookup) },
            BaStatus::Ok
        );
    }

    #[test]
    fn live_scene_syncs_in_memory_with_native_engine() {
        let mut eng = NativeEngine::new().unwrap();
        let live = LiveScene::new().unwrap();
        let h = live.handle();
        unsafe {
            let mut m_id = 0u32;
            let pbr = BaPbr {
                base_color: [0.8, 0.2, 0.1],
                metallic: 0.9,
                roughness: 0.25,
                ior: 1.5,
                specular: 0.5,
                ..Default::default()
            };
            assert_eq!(ba_scene_pbr(h, c"Copper".as_ptr(), &pbr, &mut m_id), BaStatus::Ok);
            let mut b_id = 0u32;
            assert_eq!(
                ba_scene_primitive(h, c"Anvil".as_ptr(), 0, 1.2, 0.6, 0.8, 0, &mut b_id),
                BaStatus::Ok
            );
            assert_eq!(ba_scene_assign(h, b_id, m_id), BaStatus::Ok);
            let lamp = BaLight {
                kind: 4,
                eye: [1.5, -2.0, 2.5],
                target: [0.0, 0.0, 0.4],
                rgb: [1.0, 0.95, 0.9],
                energy: 140.0,
                size: 1.2,
                kelvin: 0.0,
                angle: 1.0,
                blend: 0.25,
            };
            assert_eq!(ba_scene_light(h, &lamp), BaStatus::Ok);
        }

        live.sync_to_engine(&mut eng).unwrap();
        assert!(eng.find(Kind::Object, "Anvil").is_ok());
        assert!(eng.find(Kind::Material, "Copper").is_ok());
        assert!(eng.find(Kind::Object, "BaLight.0").is_ok());

        // Round-trip back into a fresh LiveScene from NativeEngine in memory.
        let live2 = LiveScene::new().unwrap();
        live2.sync_from_engine(&eng).unwrap();
        let mut found = 0u32;
        assert_eq!(
            unsafe { ba_scene_find_mesh(live2.handle(), c"Anvil".as_ptr(), &mut found) },
            BaStatus::Ok
        );
        let mut mat_found = 0u32;
        assert_eq!(
            unsafe { ba_scene_find_material(live2.handle(), c"Copper".as_ptr(), &mut mat_found) },
            BaStatus::Ok
        );
        let mut lcount = 0u32;
        assert_eq!(
            unsafe { ba_scene_light_count(live2.handle(), &mut lcount) },
            BaStatus::Ok
        );
        assert_eq!(lcount, 1);
    }

    #[test]
    fn frame0_camera_dof_syncs_cleanly_to_and_from_native_engine() {
        let cam = film::BaCamera {
            eye: [0.0, -3.0, 1.5],
            target: [0.0, 0.0, 0.5],
            lens_mm: 42.0,
            focus_m: 3.0,
            fstop: 2.8,
            shutter: 0.0,
            shutter_open: 0.0,
            shutter_close: 0.0,
            continuous: 0,
        };
        // Case 1: default factory NativeEngine + frame-0 shot with active DOF
        {
            let mut eng = NativeEngine::new().unwrap();
            let live = LiveScene::new().unwrap();
            assert_eq!(
                unsafe { film::ba_scene_shot(live.handle(), 0, c"hero".as_ptr(), &cam) },
                BaStatus::Ok
            );
            live.sync_to_engine(&mut eng)
                .expect("frame-0 shot DOF must sync cleanly to factory NativeEngine");
            let scene_h = eng.active_scene().unwrap();
            let cam_obj = eng.ptr(scene_h, "camera").unwrap().unwrap();
            let cam_data = eng.ptr(cam_obj, "data").unwrap().unwrap();
            assert_eq!(eng.get_json(cam_data, "dof.use_dof").unwrap(), json!(true));
            assert!(
                (eng.get_json(cam_data, "dof.focus_distance")
                    .unwrap()
                    .as_f64()
                    .unwrap()
                    - 3.0)
                    .abs()
                    < 1e-4
            );
            assert!(
                (eng.get_json(cam_data, "dof.aperture_fstop")
                    .unwrap()
                    .as_f64()
                    .unwrap()
                    - 2.8)
                    .abs()
                    < 1e-4
            );
            assert!(
                (eng.get_json(cam_data, "dof.aperture_ratio")
                    .unwrap()
                    .as_f64()
                    .unwrap()
                    - 1.0)
                    .abs()
                    < 1e-4
            );

            // Round-trip sync_from_engine -> sync_to_engine preserves active DOF cleanly
            let live2 = LiveScene::new().unwrap();
            live2.sync_from_engine(&eng).unwrap();
            live2
                .sync_to_engine(&mut eng)
                .expect("round-trip DOF sync must succeed");
            assert_eq!(eng.get_json(cam_data, "dof.use_dof").unwrap(), json!(true));
        }

        // Case 2: freshly created Camera datablock (no active camera in NativeEngine)
        {
            let mut eng = NativeEngine::new().unwrap();
            let scene_h = eng.active_scene().unwrap();
            eng.set_ptr(scene_h, "camera", None).unwrap();
            let live = LiveScene::new().unwrap();
            assert_eq!(
                unsafe { film::ba_scene_shot(live.handle(), 0, c"hero".as_ptr(), &cam) },
                BaStatus::Ok
            );
            live.sync_to_engine(&mut eng)
                .expect("frame-0 shot DOF must sync cleanly when creating Camera datablock");
        }

        // Case 3: frame-0 keyframed DOF (`ba_camera_key_dof`) without explicit shot
        {
            let mut eng = NativeEngine::new().unwrap();
            let live = LiveScene::new().unwrap();
            assert_eq!(
                film::ba_camera_key_dof(live.handle(), 0, 2.25, 1.8),
                BaStatus::Ok
            );
            live.sync_to_engine(&mut eng)
                .expect("frame-0 key_dof must sync cleanly to NativeEngine");
            let scene_h = eng.active_scene().unwrap();
            let cam_obj = eng.ptr(scene_h, "camera").unwrap().unwrap();
            let cam_data = eng.ptr(cam_obj, "data").unwrap().unwrap();
            assert_eq!(eng.get_json(cam_data, "dof.use_dof").unwrap(), json!(true));
            assert!(
                (eng.get_json(cam_data, "dof.focus_distance")
                    .unwrap()
                    .as_f64()
                    .unwrap()
                    - 2.25)
                    .abs()
                    < 1e-4
            );
            assert!(
                (eng.get_json(cam_data, "dof.aperture_fstop")
                    .unwrap()
                    .as_f64()
                    .unwrap()
                    - 1.8)
                    .abs()
                    < 1e-4
            );
        }
    }

    #[test]
    fn engine_shader_socket_errors_name_node_type_id_and_valid_sockets() {
        let mut eng = NativeEngine::new().unwrap();
        let mut overlay = crate::engine::overlay::EngineOverlay::default();
        let (out_err, in_err) = crate::with_engine_scene_overlay(&mut eng, &mut overlay, |s| unsafe {
            let mut mat = 0u32;
            let pbr = BaPbr {
                base_color: [0.8, 0.8, 0.8],
                roughness: 0.5,
                ior: 1.5,
                specular: 0.5,
                ..Default::default()
            };
            assert_eq!(ba_scene_pbr(s, c"DiagMat".as_ptr(), &pbr, &mut mat), BaStatus::Ok);
            let mut noise = 0u32;
            assert_eq!(
                ba_shader_node_add(s, mat, c"noise_texture".as_ptr(), &mut noise),
                BaStatus::Ok
            );
            let st_out = ba_shader_link(
                s,
                mat,
                noise,
                c"value".as_ptr(),
                1,
                c"roughness".as_ptr(),
            );
            assert_eq!(st_out, BaStatus::InvalidArgument);
            let out_err = last_error_string();

            let st_in = ba_shader_link(
                s,
                mat,
                noise,
                c"fac".as_ptr(),
                1,
                c"glossiness".as_ptr(),
            );
            assert_eq!(st_in, BaStatus::InvalidArgument);
            let in_err = last_error_string();
            (out_err, in_err)
        })
        .0;
        assert!(out_err.contains("ShaderNodeTexNoise"), "{out_err}");
        assert!(out_err.contains("valid outputs:"), "{out_err}");
        assert!(out_err.contains("Fac"), "{out_err}");
        assert!(out_err.contains("Color"), "{out_err}");
        assert!(in_err.contains("ShaderNodeBsdfPrincipled"), "{in_err}");
        assert!(in_err.contains("valid inputs:"), "{in_err}");
        assert!(in_err.contains("Roughness"), "{in_err}");
        assert!(in_err.contains("Base Color"), "{in_err}");
    }

    #[test]
    fn scene_render_ex_forwards_denoise_flag_and_rejects_invalid() {
        let mut eng = NativeEngine::new().unwrap();
        let mut overlay = crate::engine::overlay::EngineOverlay::default();
        let tmp = tempfile::tempdir().unwrap();
        let out_raw = CString::new(tmp.path().join("raw.png").to_str().unwrap()).unwrap();
        let out_dn = CString::new(tmp.path().join("dn.png").to_str().unwrap()).unwrap();
        let mut seen_denoise: Vec<bool> = Vec::new();
        let mut hook = |_snap: std::sync::Arc<ba_scene_graph::Snapshot>,
                        w: u32,
                        h: u32,
                        _spp: u32,
                        _dev: &str,
                        denoise: bool|
         -> anyhow::Result<crate::RenderedFrame> {
            seen_denoise.push(denoise);
            Ok(crate::RenderedFrame {
                width: w,
                height: h,
                rgba8: vec![255u8; (w * h * 4) as usize],
                linear: vec![[1.0; 4]; (w * h) as usize],
                elapsed_ms: 1.5,
            })
        };
        crate::with_host_context_full(Some(tmp.path().to_path_buf()), Some(&mut hook), || {
            let _ = crate::with_engine_scene_overlay(&mut eng, &mut overlay, |s| unsafe {
                let film = BaFilm {
                    width: 8,
                    height: 8,
                    samples: 1,
                    columns: 0,
                    shutter: 0.0,
                };
                let frame = 0u32;
                assert_eq!(
                    ba_scene_render_ex(s, &film, c"CPU".as_ptr(), &frame, 1, 2, out_raw.as_ptr()),
                    BaStatus::InvalidArgument
                );
                assert_eq!(
                    ba_scene_render_ex(s, &film, c"CPU".as_ptr(), &frame, 1, 0, out_raw.as_ptr()),
                    BaStatus::Ok
                );
                assert_eq!(
                    ba_scene_render_ex(s, &film, c"CPU".as_ptr(), &frame, 1, 1, out_dn.as_ptr()),
                    BaStatus::Ok
                );
            });
        });
        assert_eq!(seen_denoise, vec![false, true]);
        assert!(tmp.path().join("raw.png").is_file());
        assert!(tmp.path().join("dn.png").is_file());
    }
}
