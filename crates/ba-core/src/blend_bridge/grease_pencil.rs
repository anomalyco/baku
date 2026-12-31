//! Blender 5.3 Grease Pencil v3 (`OB_GREASE_PENCIL` / `ID_GP`) evaluation,
//! modifier stack, parallel camera-facing ribbon and fill triangulation,
//! held-frame caching, and Cycles shader generation.
//!
//! Scenes without `ObjectType::GreasePencil` return immediately with zero
//! allocations and zero lock acquisitions.

use super::{eval::lattice_geometry, geometry, image, key, matrix, ramp, rigs};
use anyhow::Result;
use ba_data_abi::blend::{
    Blend,
    grease_pencil::{
        CURVE_TYPE_BEZIER, CURVE_TYPE_CATMULL_ROM, GpBlendMode, GpCapType, GpColorMode, GpDrawing,
        GpFillStyle, GpGradientType, GpInfluence, GpLayer, GpMaterialMode, GpMaterialStyle,
        GpModifier, GpModifierKind, GpStrokeStyle, GpTimeSegment, GreasePencil,
        OB_USE_GPENCIL_LIGHTS, read_gp_modifiers, read_material_gp_style,
    },
    material::{ColorRamp, RampStop},
    scene::{InstanceMode, Object, ObjectType},
};
use ba_data_abi::scene_graph::{
    Attribute, Id, MaterialGraph, Mesh as SceneMesh, NULL, Scene,
    shader::{Link, Node, Value},
};
use glam::{Mat3, Mat4, Quat, Vec2, Vec3};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    f32::consts::{PI, TAU},
    path::Path,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

const GP_COLOR_ATTR: &str = "gp_color";
const FRAC_1_SQRT_3: f32 = 0.577_350_26;
const CAP_SEGMENTS: usize = 10;
const DOT_SEGMENTS: usize = 16;
const OPAQUE_EPS: f32 = 1.0 - 1e-5;

// --- Held-frame & drawing-decode cache ---

#[derive(Default)]
struct GpCache {
    document_id: Option<Id>,
    drawings: HashMap<(u64, usize), Arc<GpDrawing>>,
    meshes: HashMap<(u64, [u8; 32]), Arc<CachedGpOutput>>,
}

static GP_CACHE: OnceLock<Mutex<GpCache>> = OnceLock::new();
static DRAWING_HITS: AtomicU64 = AtomicU64::new(0);
static DRAWING_MISSES: AtomicU64 = AtomicU64::new(0);
static MESH_HITS: AtomicU64 = AtomicU64::new(0);
static MESH_MISSES: AtomicU64 = AtomicU64::new(0);

/// Cache hit/miss counters for Grease Pencil v3 decoding and triangulation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GpCacheStats {
    pub drawing_hits: u64,
    pub drawing_misses: u64,
    pub mesh_hits: u64,
    pub mesh_misses: u64,
}

/// Snapshot the global Grease Pencil v3 cache counters.
pub fn cache_stats() -> GpCacheStats {
    GpCacheStats {
        drawing_hits: DRAWING_HITS.load(Ordering::Relaxed),
        drawing_misses: DRAWING_MISSES.load(Ordering::Relaxed),
        mesh_hits: MESH_HITS.load(Ordering::Relaxed),
        mesh_misses: MESH_MISSES.load(Ordering::Relaxed),
    }
}

fn cache_lock() -> &'static Mutex<GpCache> {
    GP_CACHE.get_or_init(|| Mutex::new(GpCache::default()))
}

fn ensure_cache_doc(cache: &mut GpCache, document_id: Id) {
    if cache.document_id != Some(document_id) {
        cache.document_id = Some(document_id);
        cache.drawings.clear();
        cache.meshes.clear();
    }
}

fn get_or_decode_drawing(
    blend: &Blend<'_>,
    document_id: Id,
    gp: &GreasePencil,
    drawing_index: usize,
) -> Option<Arc<GpDrawing>> {
    {
        let mut guard = cache_lock().lock().unwrap_or_else(|e| e.into_inner());
        ensure_cache_doc(&mut guard, document_id);
        if let Some(hit) = guard.drawings.get(&(gp.old, drawing_index)) {
            DRAWING_HITS.fetch_add(1, Ordering::Relaxed);
            return Some(Arc::clone(hit));
        }
    }
    DRAWING_MISSES.fetch_add(1, Ordering::Relaxed);
    let decoded = Arc::new(gp.decode_drawing(blend, drawing_index)?);
    let mut guard = cache_lock().lock().unwrap_or_else(|e| e.into_inner());
    ensure_cache_doc(&mut guard, document_id);
    guard
        .drawings
        .insert((gp.old, drawing_index), Arc::clone(&decoded));
    Some(decoded)
}

#[derive(Clone, Debug, PartialEq)]
enum GpShaderKind {
    Solid,
    Textured {
        image_old: u64,
        mix_tex_bits: u32,
        clamp: bool,
    },
    Gradient {
        radial: bool,
        ramp: ColorRamp,
    },
}

#[derive(Clone, Debug, PartialEq)]
struct GpShaderSpec {
    use_lights: bool,
    opaque: bool,
    blend_mode: GpBlendMode,
    kind: GpShaderKind,
    digest: u64,
}

impl GpShaderSpec {
    fn new(use_lights: bool, opaque: bool, blend_mode: GpBlendMode, kind: GpShaderKind) -> Self {
        let mut h = blake3::Hasher::new();
        h.update(&[u8::from(use_lights), u8::from(opaque), blend_mode as u8]);
        match &kind {
            GpShaderKind::Solid => {
                h.update(&[0]);
            }
            GpShaderKind::Textured {
                image_old,
                mix_tex_bits,
                clamp,
            } => {
                h.update(&[1]);
                h.update(&image_old.to_le_bytes());
                h.update(&mix_tex_bits.to_le_bytes());
                h.update(&[u8::from(*clamp)]);
            }
            GpShaderKind::Gradient { radial, ramp } => {
                h.update(&[2, u8::from(*radial)]);
                h.update(&[ramp.interpolation, ramp.hue_interpolation, ramp.color_mode]);
                h.update(&(ramp.stops.len() as u32).to_le_bytes());
                for s in &ramp.stops {
                    h.update(&s.pos.to_bits().to_le_bytes());
                    for c in s.color {
                        h.update(&c.to_bits().to_le_bytes());
                    }
                }
            }
        }
        let digest = u64::from_le_bytes(h.finalize().as_bytes()[..8].try_into().unwrap());
        Self {
            use_lights,
            opaque,
            blend_mode,
            kind,
            digest,
        }
    }

    fn needs_uv(&self) -> bool {
        !matches!(self.kind, GpShaderKind::Solid)
    }
}

struct CachedGpOutput {
    positions: Vec<[f32; 3]>,
    indices: Vec<[u32; 3]>,
    normals: Vec<[f32; 3]>,
    uv: Vec<[f32; 2]>,
    tri_material: Vec<u32>,
    color_bytes: Vec<u8>,
    shaders: Vec<GpShaderSpec>,
}

#[derive(Clone, Copy, Debug)]
struct CameraView {
    pos: Vec3,
    forward: Vec3,
    right: Vec3,
    up: Vec3,
    ortho: bool,
}

impl CameraView {
    fn from_scene(scene: &Scene) -> Self {
        let cam_id = scene.render.camera;
        if cam_id != [0; 16]
            && let Some(ent) = scene.entities.get(&cam_id)
        {
            let m = matrix(ent.transform);
            let pos = m.transform_point3(Vec3::ZERO);
            let forward = m.transform_vector3(Vec3::NEG_Z).normalize_or(Vec3::Y);
            let right = m.transform_vector3(Vec3::X).normalize_or(Vec3::X);
            let up = m.transform_vector3(Vec3::Y).normalize_or(Vec3::Z);
            let ortho = scene
                .cameras
                .get(&cam_id)
                .is_some_and(|c| c.projection == 2);
            return Self {
                pos,
                forward,
                right,
                up,
                ortho,
            };
        }
        // Default to Blender's 2D Animation front view (looking along +Y).
        Self {
            pos: Vec3::new(0.0, -10.0, 0.0),
            forward: Vec3::Y,
            right: Vec3::X,
            up: Vec3::Z,
            ortho: false,
        }
    }

    #[inline]
    fn to_camera(self, world_pos: Vec3) -> Vec3 {
        if self.ortho {
            -self.forward
        } else {
            let d = self.pos - world_pos;
            d.normalize_or(-self.forward)
        }
    }

    #[inline]
    fn distance(&self, world_pos: Vec3) -> f32 {
        if self.ortho {
            10.0
        } else {
            (self.pos - world_pos).length().max(1e-4)
        }
    }

    fn hash_into(&self, h: &mut blake3::Hasher) {
        for v in [self.pos, self.forward, self.right, self.up] {
            for c in v.to_array() {
                h.update(&canon_bits(c).to_le_bytes());
            }
        }
        h.update(&[u8::from(self.ortho)]);
    }
}

#[inline]
fn canon_bits(v: f32) -> u32 {
    if v == 0.0 { 0 } else { v.to_bits() }
}

fn hash_mat4(h: &mut blake3::Hasher, m: &Mat4) {
    for c in m.to_cols_array() {
        h.update(&canon_bits(c).to_le_bytes());
    }
}

/// Evaluate and attach all visible Grease Pencil v3 objects in `objects` into `scene`.
#[allow(clippy::too_many_arguments)]
pub(super) fn stage(
    blend: &Blend<'_>,
    dir: &Path,
    scene: &mut Scene,
    objects: &[Object],
    membership: Option<&HashSet<u64>>,
    worlds: &HashMap<u64, Mat4>,
    poses: &HashMap<u64, rigs::Pose>,
    document_id: Id,
    namespace: Id,
    frame: f32,
    used_meshes: &mut HashSet<Id>,
    warnings: &mut Vec<String>,
) -> Result<()> {
    if blend.evaluation() != InstanceMode::Render {
        return Ok(());
    }
    if !objects.iter().any(|o| o.ty == ObjectType::GreasePencil) {
        return Ok(());
    }

    let cam = CameraView::from_scene(scene);
    let scene_frame = frame.floor() as i32;
    let (scene_sfra, scene_efra) = scene_frame_range(blend);

    for o in objects {
        if o.ty != ObjectType::GreasePencil {
            continue;
        }
        if membership.is_some_and(|ids| !ids.contains(&o.old)) {
            continue;
        }
        let ent_id = key(namespace, b"OB", o.old);
        let Some(ent_vis) = scene.entities.get(&ent_id).map(|e| e.visibility) else {
            continue;
        };
        if ent_vis == 0 {
            continue;
        }
        let Some(gp) = blend.grease_pencil(o.data) else {
            continue;
        };
        let ob_world = worlds
            .get(&o.old)
            .copied()
            .unwrap_or_else(|| Mat4::from_cols_array_2d(&o.matrix_world));
        if !ob_world.is_finite() || ob_world.determinant().abs() < 1e-12 {
            continue;
        }
        let ob_use_lights = blend
            .get(o.old)
            .is_some_and(|v| (v.int("dtx") & OB_USE_GPENCIL_LIGHTS) != 0);

        let (slot_mats, styles) = collect_object_styles(blend, o, &gp);
        let modifiers: Vec<GpModifier> = read_gp_modifiers(blend, o.old)
            .into_iter()
            .filter(|m| m.show_render)
            .collect();

        // Resolve active drawing per layer (applying GP_TIME modifiers first).
        let mut active_by_name: HashMap<&str, Option<usize>> =
            HashMap::with_capacity(gp.layers.len());
        let mut layer_frames: Vec<Option<(i32, usize)>> = Vec::with_capacity(gp.layers.len());
        for layer in &gp.layers {
            let eval_frame =
                remap_layer_frame(&gp, layer, &modifiers, scene_frame, scene_sfra, scene_efra);
            let resolved = layer.frame_at(eval_frame).and_then(|(start_key, f)| {
                let idx = usize::try_from(f.drawing_index).ok()?;
                (idx < gp.drawing_ptrs.len()).then_some((start_key, idx))
            });
            active_by_name.insert(layer.name.as_str(), resolved.map(|(_, i)| i));
            layer_frames.push(resolved);
        }

        // Collect visible active layers and their object-space transforms.
        let mut active_layers: Vec<ActiveLayer<'_>> = Vec::new();
        for (layer, resolved) in gp.layers.iter().zip(layer_frames.iter()) {
            if !layer.visible || layer.opacity <= 0.0 {
                continue;
            }
            let Some(&(start_frame, drawing_index)) = resolved.as_ref() else {
                continue;
            };
            // If all active non-inverted mask layers have no active drawing, this layer is masked out.
            if layer.use_masks && is_masked_out_by_empty_masks(layer, &active_by_name) {
                continue;
            }
            let layer_to_ob = layer_to_object_space(layer, ob_world, worlds, poses, blend);
            if !layer_to_ob.is_finite() {
                continue;
            }
            active_layers.push(ActiveLayer {
                layer,
                start_frame,
                drawing_index,
                layer_to_ob,
                use_lights: ob_use_lights && layer.use_lights,
            });
        }

        if active_layers.is_empty() {
            if let Some(ent) = scene.entities.get_mut(&ent_id) {
                ent.geometry = [0; 16];
                ent.visibility = 0;
            }
            continue;
        }

        let eval_hash = compute_eval_hash(
            blend,
            o,
            &gp,
            &active_layers,
            &modifiers,
            &slot_mats,
            &styles,
            &ob_world,
            &cam,
            worlds,
            poses,
            frame,
        );

        let cached_opt = {
            let mut guard = cache_lock().lock().unwrap_or_else(|e| e.into_inner());
            ensure_cache_doc(&mut guard, document_id);
            guard.meshes.get(&(o.old, eval_hash)).cloned()
        };

        let output = if let Some(hit) = cached_opt {
            MESH_HITS.fetch_add(1, Ordering::Relaxed);
            hit
        } else {
            MESH_MISSES.fetch_add(1, Ordering::Relaxed);
            let built = Arc::new(build_gp_object(
                blend,
                document_id,
                o,
                &gp,
                &active_layers,
                &modifiers,
                &slot_mats,
                &styles,
                ob_world,
                cam,
                worlds,
                poses,
                frame,
            ));
            let mut guard = cache_lock().lock().unwrap_or_else(|e| e.into_inner());
            ensure_cache_doc(&mut guard, document_id);
            guard.meshes.insert((o.old, eval_hash), Arc::clone(&built));
            built
        };

        if output.indices.is_empty() || output.positions.is_empty() {
            if let Some(ent) = scene.entities.get_mut(&ent_id) {
                ent.geometry = [0; 16];
                ent.visibility = 0;
            }
            continue;
        }

        // Intern GP shader materials deterministically.
        let mut slots = Vec::with_capacity(output.shaders.len());
        for spec in &output.shaders {
            let mat_id = key(namespace, b"GPMA", spec.digest);
            if !scene.materials.contains_key(&mat_id) {
                let graph = build_gp_shader(blend, dir, scene, spec, warnings)?;
                scene.materials.insert(mat_id, graph);
            }
            slots.push(mat_id);
        }

        let attr_name = scene.resources.string(GP_COLOR_ATTR)?;
        let attr_data = scene.resources.raw(8, output.color_bytes.clone())?;
        let attrs = vec![Attribute {
            name: attr_name,
            domain: 1, // per-vertex
            format: 8, // float4 RGBA
            semantic: 0,
            flags: 0,
            count: output.positions.len() as u64,
            data: attr_data,
        }];

        let mesh_id = key(namespace, b"GP", o.old);
        let tri_count = output.indices.len();
        let scene_mesh = SceneMesh {
            positions: output.positions.clone(),
            indices: output.indices.clone(),
            normals: output.normals.clone(),
            corner_normals: false,
            uv: output.uv.clone(),
            tri_material: output.tri_material.clone(),
            tri_flags: vec![0; tri_count],
            attrs,
            slots,
            author_topology: NULL,
            deform: NULL,
        };
        scene.meshes.insert(mesh_id, scene_mesh);
        used_meshes.insert(mesh_id);

        if let Some(ent) = scene.entities.get_mut(&ent_id) {
            ent.geometry = mesh_id;
            // Grease Pencil renders as a camera-visible pass in Blender: it does
            // not cast shadows or emit indirect GI onto neighboring 3D geometry.
            ent.visibility &= 1;
        }
    }

    Ok(())
}

struct ActiveLayer<'a> {
    layer: &'a GpLayer,
    start_frame: i32,
    drawing_index: usize,
    layer_to_ob: Mat4,
    use_lights: bool,
}

fn scene_frame_range(blend: &Blend<'_>) -> (i32, i32) {
    let sc = blend
        .ids("GLOB")
        .next()
        .and_then(|v| v.follow("curscene"))
        .filter(|v| v.ty() == "Scene")
        .or_else(|| blend.ids("SC").next());
    let Some(sc) = sc else {
        return (1, 250);
    };
    let sfra = sc.int("r.sfra") as i32;
    let efra = sc.int("r.efra") as i32;
    if efra >= sfra { (sfra, efra) } else { (1, 250) }
}

fn is_masked_out_by_empty_masks(
    layer: &GpLayer,
    active_by_name: &HashMap<&str, Option<usize>>,
) -> bool {
    let mut has_positive_mask = false;
    let mut any_positive_active = false;
    for mask in &layer.masks {
        if mask.hide || mask.invert {
            continue;
        }
        has_positive_mask = true;
        if active_by_name
            .get(mask.layer_name.as_str())
            .is_some_and(Option::is_some)
        {
            any_positive_active = true;
            break;
        }
    }
    has_positive_mask && !any_positive_active
}

fn collect_object_styles(
    blend: &Blend<'_>,
    o: &Object,
    gp: &GreasePencil,
) -> (Vec<u64>, Vec<GpMaterialStyle>) {
    let count = o.material_slots.len().max(gp.materials.len());
    if count == 0 {
        return (vec![0], vec![GpMaterialStyle::default()]);
    }
    let mut mats = Vec::with_capacity(count);
    let mut styles = Vec::with_capacity(count);
    for i in 0..count {
        let mat_old = o
            .material_slots
            .get(i)
            .map(|s| s.material)
            .filter(|&m| m != 0)
            .or_else(|| gp.materials.get(i).copied())
            .unwrap_or(0);
        let style = read_material_gp_style(blend, mat_old).unwrap_or_default();
        mats.push(mat_old);
        styles.push(style);
    }
    (mats, styles)
}

#[inline]
fn euler_xyz_mat4(rot: [f32; 3]) -> Mat4 {
    Mat4::from_quat(
        Quat::from_rotation_z(rot[2])
            * Quat::from_rotation_y(rot[1])
            * Quat::from_rotation_x(rot[0]),
    )
}

#[inline]
fn loc_rot_scale(loc: [f32; 3], rot: [f32; 3], scale: [f32; 3]) -> Mat4 {
    Mat4::from_translation(Vec3::from(loc))
        * euler_xyz_mat4(rot)
        * Mat4::from_scale(Vec3::from(scale))
}

fn layer_to_object_space(
    layer: &GpLayer,
    ob_world: Mat4,
    worlds: &HashMap<u64, Mat4>,
    poses: &HashMap<u64, rigs::Pose>,
    blend: &Blend<'_>,
) -> Mat4 {
    let local = loc_rot_scale(layer.translation, layer.rotation, layer.scale);
    if layer.parent == 0 {
        return local;
    }
    let parent_world = worlds
        .get(&layer.parent)
        .copied()
        .or_else(|| {
            blend
                .object_world(layer.parent)
                .map(|m| Mat4::from_cols_array_2d(&m))
        })
        .unwrap_or(Mat4::IDENTITY);
    let parent_to_world = if !layer.parent_bone.is_empty() {
        if let Some(pose_mat) = bone_pose_matrix(blend, layer.parent, &layer.parent_bone, poses) {
            parent_world * pose_mat
        } else {
            parent_world
        }
    } else {
        parent_world
    };
    let parent_inv = Mat4::from_cols_array_2d(&layer.parent_inv);
    ob_world.inverse() * parent_to_world * parent_inv * local
}

fn bone_pose_matrix(
    blend: &Blend<'_>,
    arm_old: u64,
    bone_name: &str,
    poses: &HashMap<u64, rigs::Pose>,
) -> Option<Mat4> {
    if let Some(pose) = poses.get(&arm_old)
        && let Some(&(m, _)) = pose.bones.get(bone_name)
    {
        return Some(m);
    }
    let arm_ob = blend.get(arm_old)?;
    let pose = arm_ob.follow("pose")?;
    let ch = pose
        .list("chanbase")
        .find(|c| c.string("name") == bone_name)?;
    let flat = ch.floats::<16>("pose_mat");
    if !flat.iter().all(|v| v.is_finite()) || flat == [0.0; 16] {
        return None;
    }
    Some(Mat4::from_cols_array(&flat))
}

#[allow(clippy::too_many_arguments)]
fn compute_eval_hash(
    blend: &Blend<'_>,
    o: &Object,
    gp: &GreasePencil,
    active_layers: &[ActiveLayer<'_>],
    modifiers: &[GpModifier],
    slot_mats: &[u64],
    styles: &[GpMaterialStyle],
    ob_world: &Mat4,
    cam: &CameraView,
    worlds: &HashMap<u64, Mat4>,
    poses: &HashMap<u64, rigs::Pose>,
    frame: f32,
) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(&o.old.to_le_bytes());
    h.update(&gp.old.to_le_bytes());
    h.update(&gp.flag.to_le_bytes());
    h.update(&gp.file_version.0.to_le_bytes());
    h.update(&gp.file_version.1.to_le_bytes());
    hash_mat4(&mut h, ob_world);
    cam.hash_into(&mut h);

    h.update(&(active_layers.len() as u32).to_le_bytes());
    for al in active_layers {
        h.update(&(al.layer.index as u32).to_le_bytes());
        h.update(&(al.drawing_index as u32).to_le_bytes());
        h.update(&gp.drawing_ptrs[al.drawing_index].to_le_bytes());
        h.update(&[u8::from(al.use_lights), al.layer.blend_mode as u8]);
        h.update(&canon_bits(al.layer.opacity).to_le_bytes());
        h.update(&canon_bits(al.layer.radius_offset).to_le_bytes());
        for c in al.layer.tint_color {
            h.update(&canon_bits(c).to_le_bytes());
        }
        hash_mat4(&mut h, &al.layer_to_ob);
    }

    h.update(&(slot_mats.len() as u32).to_le_bytes());
    for (&m_old, s) in slot_mats.iter().zip(styles.iter()) {
        h.update(&m_old.to_le_bytes());
        h.update(&s.flag.to_le_bytes());
        h.update(&s.stroke_image.to_le_bytes());
        h.update(&s.fill_image.to_le_bytes());
        h.update(&[
            s.stroke_style as u8,
            s.fill_style as u8,
            s.gradient_type as u8,
            s.mode as u8,
        ]);
        for c in s
            .stroke_rgba
            .iter()
            .chain(s.fill_rgba.iter())
            .chain(s.mix_rgba.iter())
        {
            h.update(&canon_bits(*c).to_le_bytes());
        }
        for v in [
            s.mix_factor,
            s.mix_stroke_factor,
            s.texture_angle,
            s.texture_scale[0],
            s.texture_scale[1],
            s.texture_offset[0],
            s.texture_offset[1],
            s.texture_pixsize,
            s.alignment_rotation,
        ] {
            h.update(&canon_bits(v).to_le_bytes());
        }
        if let Some(g) = &s.gradient {
            h.update(&[g.interpolation, g.hue_interpolation, g.color_mode]);
            for st in &g.stops {
                h.update(&canon_bits(st.pos).to_le_bytes());
                for c in st.color {
                    h.update(&canon_bits(c).to_le_bytes());
                }
            }
        }
    }

    h.update(&(modifiers.len() as u32).to_le_bytes());
    for m in modifiers {
        h.update(&m.old.to_le_bytes());
        h.update(format!("{:?}", m.kind).as_bytes());
        h.update(format!("{:?}", m.influence).as_bytes());
        match &m.kind {
            GpModifierKind::Noise {
                use_random,
                noise_mode,
                step,
                ..
            } if *use_random => {
                if *noise_mode == 1 {
                    for al in active_layers {
                        h.update(&al.start_frame.to_le_bytes());
                    }
                } else {
                    let bucket = (frame / (*step).max(1) as f32).floor() as i32;
                    h.update(&bucket.to_le_bytes());
                }
            }
            GpModifierKind::Array { object, .. }
            | GpModifierKind::Mirror { object, .. }
            | GpModifierKind::Tint { object, .. }
                if *object != 0 =>
            {
                if let Some(w) = worlds.get(object) {
                    hash_mat4(&mut h, w);
                }
            }
            GpModifierKind::Lattice { object, .. } if *object != 0 => {
                if let Some(w) = worlds.get(object) {
                    hash_mat4(&mut h, w);
                }
                if let Some(lat_ob) = blend.get(*object) {
                    let data = lat_ob.ptr("data");
                    if let Some(lat) = blend.get(data)
                        && let Some(def) = lat.data("def")
                    {
                        h.update(def);
                    }
                }
            }
            GpModifierKind::Armature { object, .. } if *object != 0 => {
                if let Some(w) = worlds.get(object) {
                    hash_mat4(&mut h, w);
                }
                if let Some(pose) = poses.get(object) {
                    hash_mat4(&mut h, &pose.world);
                    let mut names: Vec<&String> = pose.bones.keys().collect();
                    names.sort();
                    for name in names {
                        h.update(name.as_bytes());
                        hash_mat4(&mut h, &pose.bones[name].0);
                    }
                }
            }
            _ => {}
        }
    }

    *h.finalize().as_bytes()
}

// --- Time modifier ---

fn remap_layer_frame(
    gp: &GreasePencil,
    layer: &GpLayer,
    modifiers: &[GpModifier],
    scene_frame: i32,
    scene_sfra: i32,
    scene_efra: i32,
) -> i32 {
    let mut cur = scene_frame;
    for m in modifiers {
        let GpModifierKind::Time {
            keep_loop,
            custom_range,
            offset,
            frame_scale,
            mode,
            sfra,
            efra,
            segments,
        } = &m.kind
        else {
            continue;
        };
        if !layer_matches_influence(gp, layer, &m.influence) {
            continue;
        }
        if *mode == 2 {
            // FIX
            cur = *offset;
            continue;
        }
        let (range_start, range_end) = if *custom_range {
            (*sfra, (*efra).max(*sfra))
        } else {
            (scene_sfra, scene_efra.max(scene_sfra))
        };
        let local = (cur as f32 * *frame_scale + *offset as f32).floor() as i32;
        if *mode == 4 && !segments.is_empty() {
            cur = remap_time_chain(local, range_start, *keep_loop, segments);
            continue;
        }
        let len = (range_end - range_start + 1).max(1);
        let rel = local - range_start;
        cur = match *mode {
            0 => {
                // NORMAL
                if *keep_loop {
                    range_start + rel.rem_euclid(len)
                } else {
                    local.clamp(range_start, range_end)
                }
            }
            1 => {
                // REVERSE
                if *keep_loop {
                    range_end - rel.rem_euclid(len)
                } else {
                    (range_end - rel).clamp(range_start, range_end)
                }
            }
            3 => {
                // PINGPONG
                if len <= 1 {
                    range_start
                } else {
                    let period = (len - 1) * 2;
                    let p = if *keep_loop {
                        rel.rem_euclid(period)
                    } else {
                        rel.clamp(0, period)
                    };
                    if p < len {
                        range_start + p
                    } else {
                        range_end - (p - (len - 1))
                    }
                }
            }
            _ => local,
        };
    }
    cur
}

fn remap_time_chain(
    local: i32,
    base_start: i32,
    keep_loop: bool,
    segments: &[GpTimeSegment],
) -> i32 {
    let mut total: i64 = 0;
    for seg in segments {
        let len = i64::from((seg.end - seg.start).abs() + 1);
        let unit = if seg.mode == 2 && len > 1 {
            (len - 1) * 2
        } else {
            len
        };
        total += unit * i64::from(seg.repeat.max(1));
    }
    if total <= 0 {
        return local;
    }
    let rel = i64::from(local - base_start);
    let mut pos = if keep_loop {
        rel.rem_euclid(total)
    } else {
        rel.clamp(0, total - 1)
    };
    for seg in segments {
        let (s, e) = (seg.start.min(seg.end), seg.start.max(seg.end));
        let len = i64::from(e - s + 1);
        let unit = if seg.mode == 2 && len > 1 {
            (len - 1) * 2
        } else {
            len
        };
        let span = unit * i64::from(seg.repeat.max(1));
        if pos < span {
            let p = pos % unit;
            return match seg.mode {
                1 => e - p as i32,
                2 if p >= len => e - (p - (len - 1)) as i32,
                _ => s + p as i32,
            };
        }
        pos -= span;
    }
    local
}

// --- Influence filtering ---

fn layer_matches_influence(gp: &GreasePencil, layer: &GpLayer, inf: &GpInfluence) -> bool {
    if !inf.layer_name.is_empty() {
        let matched = if inf.use_layer_group() {
            gp.layer_in_group(layer, &inf.layer_name)
        } else {
            layer.name == inf.layer_name
        };
        if matched == inf.invert_layer() {
            return false;
        }
    }
    if inf.use_layer_pass() {
        let matched = layer.pass_index == inf.layer_pass;
        if matched == inf.invert_layer_pass() {
            return false;
        }
    }
    true
}

fn curve_matches_influence(
    mat_idx: i32,
    slot_mats: &[u64],
    styles: &[GpMaterialStyle],
    inf: &GpInfluence,
) -> bool {
    let idx = (mat_idx.max(0) as usize).min(slot_mats.len().saturating_sub(1));
    if inf.material != 0 {
        let matched = slot_mats.get(idx).copied().unwrap_or(0) == inf.material;
        if matched == inf.invert_material() {
            return false;
        }
    }
    if inf.use_material_pass() {
        let pass = styles.get(idx).map_or(0, |s| i32::from(s.pass_index));
        let matched = pass == inf.material_pass;
        if matched == inf.invert_material_pass() {
            return false;
        }
    }
    true
}

fn point_influence_weights(
    drawing: &GpDrawing,
    vgroup_names: &[String],
    inf: &GpInfluence,
) -> Vec<f32> {
    let n = drawing.point_count();
    if inf.vertex_group_name.is_empty() {
        return vec![1.0; n];
    }
    let Some(group_idx) = vgroup_names
        .iter()
        .position(|name| name == &inf.vertex_group_name)
    else {
        return vec![if inf.invert_vertex_group() { 1.0 } else { 0.0 }; n];
    };
    let invert = inf.invert_vertex_group();
    if drawing.weights.len() != n {
        return vec![if invert { 1.0 } else { 0.0 }; n];
    }
    let gid = group_idx as u32;
    drawing
        .weights
        .iter()
        .map(|ws| {
            let raw = ws
                .iter()
                .find(|&&(id, _)| id == gid)
                .map_or(0.0, |&(_, w)| w.clamp(0.0, 1.0));
            if invert { 1.0 - raw } else { raw }
        })
        .collect()
}

// --- Per-object parallel evaluation & merge ---

#[derive(Default)]
struct LayerMesh {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    colors: Vec<[f32; 4]>,
    /// Per-vertex UV (expanded to per-corner on merge when any shader needs UV).
    vert_uvs: Vec<[f32; 2]>,
    indices: Vec<[u32; 3]>,
    tri_shader: Vec<usize>,
    shaders: Vec<GpShaderSpec>,
}

impl LayerMesh {
    fn intern_shader(&mut self, spec: GpShaderSpec) -> usize {
        if let Some(i) = self.shaders.iter().position(|s| s.digest == spec.digest) {
            return i;
        }
        let i = self.shaders.len();
        self.shaders.push(spec);
        i
    }

    #[inline]
    fn push_vert(&mut self, pos: Vec3, normal: Vec3, color: [f32; 4], uv: [f32; 2]) -> u32 {
        let idx = self.positions.len() as u32;
        self.positions.push(pos.to_array());
        self.normals.push(normal.to_array());
        self.colors.push(color);
        self.vert_uvs.push(uv);
        idx
    }

    #[inline]
    fn push_tri(&mut self, a: u32, b: u32, c: u32, to_cam: Vec3, shader: usize) {
        let pa = Vec3::from(self.positions[a as usize]);
        let pb = Vec3::from(self.positions[b as usize]);
        let pc = Vec3::from(self.positions[c as usize]);
        let cross = (pb - pa).cross(pc - pa);
        if cross.length_squared() <= 1e-24 || !cross.is_finite() {
            return;
        }
        if cross.dot(to_cam) >= 0.0 {
            self.indices.push([a, b, c]);
        } else {
            self.indices.push([a, c, b]);
        }
        self.tri_shader.push(shader);
    }
}

#[allow(clippy::too_many_arguments)]
fn build_gp_object(
    blend: &Blend<'_>,
    document_id: Id,
    o: &Object,
    gp: &GreasePencil,
    active_layers: &[ActiveLayer<'_>],
    modifiers: &[GpModifier],
    slot_mats: &[u64],
    styles: &[GpMaterialStyle],
    ob_world: Mat4,
    cam: CameraView,
    worlds: &HashMap<u64, Mat4>,
    poses: &HashMap<u64, rigs::Pose>,
    frame: f32,
) -> CachedGpOutput {
    // 1. Decode active drawings (cached across held frames).
    let decoded: Vec<Option<Arc<GpDrawing>>> = active_layers
        .iter()
        .map(|al| get_or_decode_drawing(blend, document_id, gp, al.drawing_index))
        .collect();

    // 2. Evaluate modifiers per layer (parallel when multiple layers exist).
    let eval_one = |al: &ActiveLayer<'_>, base: &Option<Arc<GpDrawing>>| -> Option<GpDrawing> {
        let base = base.as_ref()?;
        if base.is_empty() {
            return None;
        }
        let mut d = (**base).clone();
        apply_layer_attributes(&mut d, al.layer);
        for m in modifiers {
            if matches!(m.kind, GpModifierKind::Time { .. }) {
                continue;
            }
            if !layer_matches_influence(gp, al.layer, &m.influence) {
                continue;
            }
            apply_modifier(
                blend,
                o,
                gp,
                al.layer,
                al.start_frame,
                m,
                &mut d,
                slot_mats,
                styles,
                ob_world,
                worlds,
                poses,
                frame,
            );
            if d.is_empty() {
                return None;
            }
        }
        let evaluated = evaluate_curve_types(&d);
        (!evaluated.is_empty()).then_some(evaluated)
    };

    let evaluated_drawings: Vec<Option<GpDrawing>> = if active_layers.len() > 1 {
        std::thread::scope(|scope| {
            let handles: Vec<_> = active_layers
                .iter()
                .zip(decoded.iter())
                .map(|(al, base)| scope.spawn(move || eval_one(al, base)))
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or(None))
                .collect()
        })
    } else {
        active_layers
            .iter()
            .zip(decoded.iter())
            .map(|(al, base)| eval_one(al, base))
            .collect()
    };

    // 3. Assign deterministic bottom-to-top 2D draw-order base slots and compute
    //    a camera-distance-scaled depth step to avoid z-fighting and parallax.
    let mut base_slots = Vec::with_capacity(active_layers.len());
    let mut total_slots = 0usize;
    for d in &evaluated_drawings {
        base_slots.push(total_slots);
        if let Some(d) = d {
            total_slots += d.curve_count() * 2;
        }
    }
    let ob_origin = ob_world.transform_point3(Vec3::ZERO);
    let ref_dist = cam.distance(ob_origin);
    let depth_step = if total_slots == 0 {
        0.0
    } else {
        let ideal = (ref_dist * 1e-4).max(1e-5);
        let max_total = ref_dist * 0.01;
        if ideal * total_slots as f32 > max_total {
            (max_total / total_slots as f32).max(1e-6)
        } else {
            ideal
        }
    };

    let ob_world_inv = ob_world.inverse();
    let ob_linear = Mat3::from_mat4(ob_world);
    let radius_world_scale = (ob_linear * Vec3::splat(FRAC_1_SQRT_3)).length();
    let normal_to_local = ob_linear.transpose();
    let use_attr_sf = gp.uses_attribute_stroke_fill();

    // 4. Triangulate layers in parallel.
    let tri_one = |al: &ActiveLayer<'_>, d: &Option<GpDrawing>, base_slot: usize| -> LayerMesh {
        let Some(d) = d else {
            return LayerMesh::default();
        };
        let mut lm = triangulate_layer(
            d,
            al,
            styles,
            use_attr_sf,
            gp.stroke_order_3d,
            base_slot,
            depth_step,
            ob_world,
            radius_world_scale,
            cam,
        );
        // Transform generated world-space vertices and normals back into object space.
        for p in &mut lm.positions {
            *p = ob_world_inv.transform_point3(Vec3::from(*p)).to_array();
        }
        for n in &mut lm.normals {
            *n = (normal_to_local * Vec3::from(*n))
                .normalize_or(Vec3::NEG_Y)
                .to_array();
        }
        lm
    };

    let layer_meshes: Vec<LayerMesh> = if active_layers.len() > 1 {
        std::thread::scope(|scope| {
            let handles: Vec<_> = active_layers
                .iter()
                .zip(evaluated_drawings.iter())
                .zip(base_slots.iter())
                .map(|((al, d), &slot)| scope.spawn(move || tri_one(al, d, slot)))
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or_default())
                .collect()
        })
    } else {
        active_layers
            .iter()
            .zip(evaluated_drawings.iter())
            .zip(base_slots.iter())
            .map(|((al, d), &slot)| tri_one(al, d, slot))
            .collect()
    };

    // 5. Merge layer meshes in exact draw order.
    let total_verts: usize = layer_meshes.iter().map(|m| m.positions.len()).sum();
    let total_tris: usize = layer_meshes.iter().map(|m| m.indices.len()).sum();
    let mut positions = Vec::with_capacity(total_verts);
    let mut normals = Vec::with_capacity(total_verts);
    let mut color_bytes = Vec::with_capacity(total_verts * 16);
    let mut indices = Vec::with_capacity(total_tris);
    let mut tri_material = Vec::with_capacity(total_tris);
    let mut shaders: Vec<GpShaderSpec> = Vec::new();
    let needs_uv = layer_meshes
        .iter()
        .any(|m| m.shaders.iter().any(GpShaderSpec::needs_uv));
    let mut uv = if needs_uv {
        Vec::with_capacity(total_tris * 3)
    } else {
        Vec::new()
    };

    for lm in layer_meshes {
        if lm.indices.is_empty() {
            continue;
        }
        let mut remap = Vec::with_capacity(lm.shaders.len());
        for spec in lm.shaders {
            let idx = if let Some(i) = shaders.iter().position(|s| s.digest == spec.digest) {
                i
            } else {
                let i = shaders.len();
                shaders.push(spec);
                i
            };
            remap.push(idx as u32);
        }
        let v_base = positions.len() as u32;
        positions.extend_from_slice(&lm.positions);
        normals.extend_from_slice(&lm.normals);
        for rgba in &lm.colors {
            for &c in rgba {
                let v = if c.is_finite() { c } else { 0.0 };
                color_bytes.extend_from_slice(&geometry::color_bytes(v));
            }
        }
        for (&[a, b, c], &sh) in lm.indices.iter().zip(lm.tri_shader.iter()) {
            indices.push([v_base + a, v_base + b, v_base + c]);
            tri_material.push(remap[sh]);
            if needs_uv {
                uv.push(lm.vert_uvs[a as usize]);
                uv.push(lm.vert_uvs[b as usize]);
                uv.push(lm.vert_uvs[c as usize]);
            }
        }
    }

    CachedGpOutput {
        positions,
        indices,
        normals,
        uv,
        tri_material,
        color_bytes,
        shaders,
    }
}

fn apply_layer_attributes(d: &mut GpDrawing, layer: &GpLayer) {
    if layer.radius_offset != 0.0 {
        for r in &mut d.radii {
            *r = (*r + layer.radius_offset).max(0.0);
        }
    }
    let tint = layer.tint_color;
    if tint[3] > 0.0 {
        let t = tint[3].clamp(0.0, 1.0);
        let mix_tint = |base: &mut [f32; 4]| {
            for k in 0..4 {
                base[k] = base[k] * (1.0 - t) + tint[k] * t;
            }
        };
        for c in &mut d.vertex_colors {
            mix_tint(c);
        }
        for c in &mut d.fill_colors {
            mix_tint(c);
        }
    }
}

// --- Modifier evaluation ---

#[allow(clippy::too_many_arguments)]
fn apply_modifier(
    blend: &Blend<'_>,
    o: &Object,
    gp: &GreasePencil,
    layer: &GpLayer,
    start_frame: i32,
    m: &GpModifier,
    d: &mut GpDrawing,
    slot_mats: &[u64],
    styles: &[GpMaterialStyle],
    ob_world: Mat4,
    worlds: &HashMap<u64, Mat4>,
    poses: &HashMap<u64, rigs::Pose>,
    frame: f32,
) {
    let curve_count = d.curve_count();
    let mask: Vec<bool> = (0..curve_count)
        .map(|c| curve_matches_influence(d.material_indices[c], slot_mats, styles, &m.influence))
        .collect();
    if !mask.iter().any(|&b| b) {
        return;
    }
    let weights = point_influence_weights(d, &gp.vertex_group_names, &m.influence);

    match &m.kind {
        GpModifierKind::Opacity {
            use_weight_as_factor,
            use_uniform_opacity,
            color_mode,
            color_factor,
            hardness_factor,
        } => {
            if matches!(color_mode, GpColorMode::Stroke | GpColorMode::Both) {
                for (c, &ok) in mask.iter().enumerate() {
                    if !ok {
                        continue;
                    }
                    for p in d.curve_range(c) {
                        let w = weights[p];
                        if w <= 0.0 {
                            continue;
                        }
                        d.opacities[p] = if *use_uniform_opacity {
                            color_factor.clamp(0.0, 1.0)
                        } else if *use_weight_as_factor {
                            w.clamp(0.0, 1.0)
                        } else {
                            (d.opacities[p] + (*color_factor - 1.0) * w).clamp(0.0, 1.0)
                        };
                    }
                }
            }
            if matches!(color_mode, GpColorMode::Fill | GpColorMode::Both) {
                for (c, &ok) in mask.iter().enumerate() {
                    if !ok {
                        continue;
                    }
                    let range = d.curve_range(c);
                    let w = range.clone().next().map_or(0.0, |p| weights[p]);
                    if *use_weight_as_factor {
                        let sw = if range.is_empty() || w <= 0.0 { 1.0 } else { w };
                        d.fill_opacities[c] = sw.clamp(0.0, 1.0);
                    } else if !range.is_empty() && w > 0.0 {
                        d.fill_opacities[c] = (*color_factor * w).clamp(0.0, 1.0);
                    }
                }
            }
            if *color_mode == GpColorMode::Hardness {
                for (c, &ok) in mask.iter().enumerate() {
                    if ok {
                        d.softness[c] =
                            (1.0 - (1.0 - d.softness[c]) * *hardness_factor).clamp(0.0, 1.0);
                    }
                }
            }
        }
        GpModifierKind::Thickness {
            normalize,
            weight_factor,
            thickness_fac,
            thickness,
        } => {
            for (c, &ok) in mask.iter().enumerate() {
                if !ok {
                    continue;
                }
                for p in d.curve_range(c) {
                    let w = weights[p];
                    if w <= 0.0 {
                        continue;
                    }
                    if !*normalize && *weight_factor {
                        d.radii[p] = (d.radii[p] * w).max(0.0);
                        continue;
                    }
                    let target = if *normalize {
                        *thickness
                    } else {
                        d.radii[p] * *thickness_fac
                    };
                    d.radii[p] = (d.radii[p] + (target - d.radii[p]) * w).max(0.0);
                }
            }
        }
        GpModifierKind::Offset {
            uniform_random_scale,
            offset_mode,
            loc,
            rot,
            scale,
            stroke_loc,
            stroke_rot,
            stroke_scale,
            seed,
            stroke_step,
            stroke_start_offset,
        } => {
            let has_global = *loc != [0.0; 3] || *rot != [0.0; 3] || *scale != [0.0; 3];
            let has_stroke =
                *stroke_loc != [0.0; 3] || *stroke_rot != [0.0; 3] || *stroke_scale != [0.0; 3];
            if !has_global && !has_stroke {
                return;
            }
            let base_seed = (*seed as u32)
                .wrapping_add(bli_hash_string(&o.name))
                .wrapping_add(bli_hash_string(&m.name));
            let rand_offset = bli_hash_int_01(base_seed);
            for (c, &ok) in mask.iter().enumerate() {
                if !ok {
                    continue;
                }
                let (lf, rf, sf) = match *offset_mode {
                    0 => {
                        let r = halton_3d(c as u32);
                        let chan = |ch: f32, rv: f64| -> f32 {
                            let x = (rv as f32 * 2.0 - 1.0 + rand_offset) % 1.0;
                            ((x * 12.9898 + ch * 78.233).sin() * 43_758.547) % 1.0
                        };
                        let lf = [chan(0.0, r[0]), chan(0.0, r[1]), chan(0.0, r[2])];
                        let rf = [chan(1.0, r[0]), chan(1.0, r[1]), chan(1.0, r[2])];
                        let sf = if *uniform_random_scale {
                            [chan(2.0, r[0]); 3]
                        } else {
                            [chan(2.0, r[0]), chan(2.0, r[1]), chan(2.0, r[2])]
                        };
                        (lf, rf, sf)
                    }
                    1 => {
                        let f = layer.index as f32;
                        ([f; 3], [f; 3], [f; 3])
                    }
                    2 => {
                        let f = d.material_indices[c].max(0) as f32;
                        ([f; 3], [f; 3], [f; 3])
                    }
                    _ => {
                        let step = (*stroke_step).max(1);
                        let f = ((c as i32 + *stroke_start_offset) / step) as f32;
                        ([f; 3], [f; 3], [f; 3])
                    }
                };
                for p in d.curve_range(c) {
                    let w = weights[p];
                    let mut pos = Vec3::from(d.positions[p]);
                    if has_stroke {
                        let mat = loc_rot_scale(
                            [
                                stroke_loc[0] * lf[0] * w,
                                stroke_loc[1] * lf[1] * w,
                                stroke_loc[2] * lf[2] * w,
                            ],
                            [
                                stroke_rot[0] * rf[0] * w,
                                stroke_rot[1] * rf[1] * w,
                                stroke_rot[2] * rf[2] * w,
                            ],
                            [
                                1.0 + stroke_scale[0] * sf[0] * w,
                                1.0 + stroke_scale[1] * sf[1] * w,
                                1.0 + stroke_scale[2] * sf[2] * w,
                            ],
                        );
                        pos = mat.transform_point3(pos);
                    }
                    if has_global {
                        let sc = [1.0 + scale[0] * w, 1.0 + scale[1] * w, 1.0 + scale[2] * w];
                        let mat = loc_rot_scale(
                            [loc[0] * w, loc[1] * w, loc[2] * w],
                            [rot[0] * w, rot[1] * w, rot[2] * w],
                            sc,
                        );
                        pos = mat.transform_point3(pos);
                        let unit_scale = (sc[0].abs() + sc[1].abs() + sc[2].abs()) / 3.0;
                        d.radii[p] = (d.radii[p] * unit_scale).max(0.0);
                    }
                    d.positions[p] = pos.to_array();
                }
            }
        }
        GpModifierKind::Noise {
            use_random,
            factor,
            factor_strength,
            factor_thickness,
            factor_uvs,
            noise_scale,
            noise_offset,
            noise_mode,
            step,
            seed,
            ..
        } => {
            let ns = noise_scale.clamp(0.0, 1.0);
            let mut base_seed = (*seed as u32)
                .wrapping_add(bli_hash_string(&o.name))
                .wrapping_add(bli_hash_string(&m.name));
            if *use_random {
                let delta = if *noise_mode == 1 {
                    start_frame
                } else {
                    (frame / (*step).max(1) as f32).floor() as i32
                };
                base_seed = base_seed.wrapping_add(delta as u32);
            }
            let off_floor = noise_offset.floor() as i32;
            let off_fract = noise_offset - noise_offset.floor();
            let sample_noise = |len: usize, s: u32, idx: usize| -> f32 {
                let v = idx as f32 * ns + off_fract;
                let i0 = (v.floor() as usize).min(len - 1);
                let i1 = (v.ceil() as usize).min(len - 1);
                let f = v - v.floor();
                let a = bli_hash_int_01(
                    s.wrapping_add((i0 as i32 + off_floor) as u32)
                        .wrapping_mul(2_654_435_761),
                );
                let b = bli_hash_int_01(
                    s.wrapping_add((i1 as i32 + off_floor) as u32)
                        .wrapping_mul(2_654_435_761),
                );
                a + (b - a) * f
            };
            for (c, &ok) in mask.iter().enumerate() {
                if !ok {
                    continue;
                }
                let range = d.curve_range(c);
                let n = range.len();
                if n == 0 {
                    continue;
                }
                let table_len = (n as f32 * ns).ceil() as usize + 2;
                let cyc = d.cyclic[c] && n > 2;
                if *factor > 0.0 && n >= 2 {
                    let plane_n = curve_plane_normal(&d.positions[range.clone()]);
                    let orig: Vec<Vec3> = d.positions[range.clone()]
                        .iter()
                        .copied()
                        .map(Vec3::from)
                        .collect();
                    let s = base_seed.wrapping_add(2).wrapping_add(c as u32);
                    for i in 0..n {
                        let p = range.start + i;
                        let prev = if i == 0 {
                            if cyc { orig[n - 1] } else { orig[0] }
                        } else {
                            orig[i - 1]
                        };
                        let next = if i + 1 == n {
                            if cyc { orig[0] } else { orig[n - 1] }
                        } else {
                            orig[i + 1]
                        };
                        let tangent = (next - prev).normalize_or(Vec3::X);
                        let binormal = tangent.cross(plane_n).normalize_or_zero();
                        let nv = sample_noise(table_len, s, i) * 2.0 - 1.0;
                        let shifted = orig[i] + binormal * (nv * weights[p] * *factor * 0.1);
                        d.positions[p] = shifted.to_array();
                    }
                }
                if *factor_thickness > 0.0 {
                    let s = base_seed.wrapping_add(c as u32);
                    for i in 0..n {
                        let p = range.start + i;
                        let nv = sample_noise(table_len, s, i) * 2.0 - 1.0;
                        d.radii[p] *= (1.0 + nv * weights[p] * *factor_thickness).max(0.0);
                    }
                }
                if *factor_strength > 0.0 {
                    let s = base_seed.wrapping_add(3).wrapping_add(c as u32);
                    for i in 0..n {
                        let p = range.start + i;
                        let nv = sample_noise(table_len, s, i);
                        d.opacities[p] = (d.opacities[p]
                            * (1.0 - nv * weights[p] * *factor_strength))
                            .clamp(0.0, 1.0);
                    }
                }
                if *factor_uvs > 0.0 {
                    let s = base_seed.wrapping_add(4).wrapping_add(c as u32);
                    for i in 0..n {
                        let p = range.start + i;
                        let nv = sample_noise(table_len, s, i) * 2.0 - 1.0;
                        d.rotations[p] += nv * weights[p] * *factor_uvs * PI;
                    }
                }
            }
        }
        GpModifierKind::Subdiv { simple, level } => {
            if *level > 0 {
                *d = subdivide_drawing(d, &mask, *simple, *level as u32);
            }
        }
        GpModifierKind::Smooth {
            mod_location,
            mod_strength,
            mod_thickness,
            mod_uv,
            keep_shape,
            smooth_ends,
            factor,
            step,
        } => {
            if *step > 0 && *factor > 0.0 {
                smooth_drawing(
                    d,
                    &mask,
                    &weights,
                    *mod_location,
                    *mod_strength,
                    *mod_thickness,
                    *mod_uv,
                    *keep_shape,
                    *smooth_ends,
                    *factor,
                    *step as usize,
                );
            }
        }
        GpModifierKind::Array {
            object,
            count,
            use_offset,
            use_relative,
            use_ob_offset,
            uniform_random_scale,
            offset,
            shift,
            rnd_offset,
            rnd_rot,
            rnd_scale,
            seed,
            mat_rpl,
        } => {
            if *count > 1 {
                apply_array(
                    o,
                    &m.name,
                    d,
                    &mask,
                    *count as usize,
                    *use_offset,
                    *use_relative,
                    *use_ob_offset,
                    *uniform_random_scale,
                    *offset,
                    *shift,
                    *rnd_offset,
                    *rnd_rot,
                    *rnd_scale,
                    *seed,
                    *mat_rpl,
                    *object,
                    ob_world,
                    worlds,
                );
            }
        }
        GpModifierKind::Mirror { object, axes } => {
            apply_mirror(d, &mask, *object, *axes, ob_world, worlds);
        }
        GpModifierKind::Armature { object, deformflag } => {
            if *object != 0 && (*deformflag & 1) != 0 {
                apply_armature(
                    blend, gp, d, &mask, &weights, *object, ob_world, worlds, poses,
                );
            }
        }
        GpModifierKind::Lattice { object, strength } => {
            if *object != 0
                && let Some(lat_world) = worlds.get(object).copied().or_else(|| {
                    blend
                        .object_world(*object)
                        .map(|wm| Mat4::from_cols_array_2d(&wm))
                })
                && let Some(deformed) = lattice_geometry::deform_points(
                    blend,
                    *object,
                    &d.positions,
                    Some(&weights),
                    *strength,
                    ob_world,
                    lat_world,
                    poses,
                )
            {
                for (c, &ok) in mask.iter().enumerate() {
                    if ok {
                        for p in d.curve_range(c) {
                            d.positions[p] = deformed[p];
                        }
                    }
                }
            }
        }
        GpModifierKind::Tint {
            use_weight_as_factor,
            color_mode,
            gradient_mode,
            factor,
            radius,
            color,
            object,
            color_ramp,
        } => {
            let grad_mat = if *gradient_mode {
                if *object == 0 {
                    return;
                }
                let Some(target_world) = worlds.get(object).copied().or_else(|| {
                    blend
                        .object_world(*object)
                        .map(|wm| Mat4::from_cols_array_2d(&wm))
                }) else {
                    return;
                };
                if target_world.determinant().abs() < 1e-12 {
                    return;
                }
                Some(target_world.inverse() * ob_world)
            } else {
                None
            };
            let base_col = |input: [f32; 4], mat_col: [f32; 4]| -> [f32; 4] {
                if input[3] == 0.0 && mat_col[3] > 0.0 {
                    mat_col
                } else {
                    input
                }
            };
            let style_of = |c: usize| -> &GpMaterialStyle {
                let idx = (d.material_indices[c].max(0) as usize).min(styles.len() - 1);
                &styles[idx]
            };
            if matches!(color_mode, GpColorMode::Stroke | GpColorMode::Both) {
                for (c, &ok) in mask.iter().enumerate() {
                    if !ok {
                        continue;
                    }
                    let mat_col = style_of(c).stroke_rgba;
                    for p in d.curve_range(c) {
                        let w = weights[p];
                        let pf = if *use_weight_as_factor {
                            w
                        } else {
                            *factor * w
                        };
                        let inp = base_col(d.vertex_colors[p], mat_col);
                        d.vertex_colors[p] = if let Some(gm) = grad_mat {
                            let gp_pos = gm.transform_point3(Vec3::from(d.positions[p]));
                            let gf = if *radius > 1e-6 {
                                (gp_pos.length() / *radius).clamp(0.0, 1.0)
                            } else {
                                0.0
                            };
                            let gc = color_ramp
                                .as_ref()
                                .map_or([color[0], color[1], color[2], 1.0], |r| {
                                    ramp::evaluate(r, gf)
                                });
                            let t = (*factor * gc[3]).clamp(0.0, 1.0);
                            [
                                inp[0] + (gc[0] - inp[0]) * t,
                                inp[1] + (gc[1] - inp[1]) * t,
                                inp[2] + (gc[2] - inp[2]) * t,
                                pf.clamp(0.0, 1.0),
                            ]
                        } else {
                            let t = pf.clamp(0.0, 1.0);
                            [
                                inp[0] + (color[0] - inp[0]) * t,
                                inp[1] + (color[1] - inp[1]) * t,
                                inp[2] + (color[2] - inp[2]) * t,
                                inp[3],
                            ]
                        };
                    }
                }
            }
            if matches!(color_mode, GpColorMode::Fill | GpColorMode::Both) {
                for (c, &ok) in mask.iter().enumerate() {
                    if !ok {
                        continue;
                    }
                    let range = d.curve_range(c);
                    let Some(first) = range.clone().next() else {
                        continue;
                    };
                    let mat_col = style_of(c).fill_rgba;
                    let w = weights[first];
                    let pf = if *use_weight_as_factor {
                        w
                    } else {
                        *factor * w
                    };
                    let inp = base_col(d.fill_colors[c], mat_col);
                    d.fill_colors[c] = if let Some(gm) = grad_mat {
                        let gp_pos = gm.transform_point3(Vec3::from(d.positions[first]));
                        let gf = if *radius > 1e-6 {
                            (gp_pos.length() / *radius).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        let gc = color_ramp
                            .as_ref()
                            .map_or([color[0], color[1], color[2], 1.0], |r| {
                                ramp::evaluate(r, gf)
                            });
                        let t = (*factor * gc[3]).clamp(0.0, 1.0);
                        [
                            inp[0] + (gc[0] - inp[0]) * t,
                            inp[1] + (gc[1] - inp[1]) * t,
                            inp[2] + (gc[2] - inp[2]) * t,
                            pf.clamp(0.0, 1.0),
                        ]
                    } else {
                        let t = pf.clamp(0.0, 1.0);
                        [
                            inp[0] + (color[0] - inp[0]) * t,
                            inp[1] + (color[1] - inp[1]) * t,
                            inp[2] + (color[2] - inp[2]) * t,
                            inp[3],
                        ]
                    };
                }
            }
        }
        GpModifierKind::Time { .. } => {}
    }
}

fn subdivide_drawing(src: &GpDrawing, mask: &[bool], simple: bool, level: u32) -> GpDrawing {
    let mut cur = src.clone();
    for _ in 0..level {
        let mut next = GpDrawing {
            old: cur.old,
            curve_offsets: vec![0],
            curve_types: cur.curve_types.clone(),
            resolutions: cur.resolutions.clone(),
            cyclic: cur.cyclic.clone(),
            material_indices: cur.material_indices.clone(),
            fill_colors: cur.fill_colors.clone(),
            fill_opacities: cur.fill_opacities.clone(),
            fill_ids: cur.fill_ids.clone(),
            has_fill_id_attr: cur.has_fill_id_attr,
            hide_stroke: cur.hide_stroke.clone(),
            has_hide_stroke_attr: cur.has_hide_stroke_attr,
            is_fill_guide: cur.is_fill_guide.clone(),
            init_times: cur.init_times.clone(),
            start_caps: cur.start_caps.clone(),
            end_caps: cur.end_caps.clone(),
            aspect_ratios: cur.aspect_ratios.clone(),
            softness: cur.softness.clone(),
            u_scales: cur.u_scales.clone(),
            u_translations: cur.u_translations.clone(),
            uv_rotations: cur.uv_rotations.clone(),
            uv_translations: cur.uv_translations.clone(),
            uv_scales: cur.uv_scales.clone(),
            ..GpDrawing::default()
        };
        let has_w = cur.weights.len() == cur.point_count();
        for (c, &ok) in mask.iter().enumerate() {
            let range = cur.curve_range(c);
            let n = range.len();
            let cyc = cur.cyclic[c] && n > 2;
            if !ok || n < 2 {
                for p in range {
                    push_point_copy(&cur, p, has_w, &mut next);
                }
                next.curve_offsets.push(next.positions.len());
                continue;
            }
            let segs = if cyc { n } else { n - 1 };
            for i in 0..n {
                let p = range.start + i;
                let mut pos = Vec3::from(cur.positions[p]);
                if !simple && (cyc || (i > 0 && i + 1 < n)) {
                    let prev = range.start + if i == 0 { n - 1 } else { i - 1 };
                    let nxt = range.start + if i + 1 == n { 0 } else { i + 1 };
                    // Uniform cubic B-spline / Catmull-Clark 1D vertex rule: (1, 6, 1) / 8.
                    pos = Vec3::from(cur.positions[prev]) * 0.125
                        + pos * 0.75
                        + Vec3::from(cur.positions[nxt]) * 0.125;
                }
                next.positions.push(pos.to_array());
                next.radii.push(cur.radii[p]);
                next.opacities.push(cur.opacities[p]);
                next.vertex_colors.push(cur.vertex_colors[p]);
                next.rotations.push(cur.rotations[p]);
                next.miter_angles.push(cur.miter_angles[p]);
                if has_w {
                    next.weights.push(cur.weights[p].clone());
                }
                if i < segs {
                    let q = range.start + (i + 1) % n;
                    push_point_lerp(&cur, p, q, 0.5, has_w, &mut next);
                }
            }
            next.curve_offsets.push(next.positions.len());
        }
        cur = next;
    }
    cur
}

fn push_point_copy(src: &GpDrawing, p: usize, has_w: bool, dst: &mut GpDrawing) {
    dst.positions.push(src.positions[p]);
    dst.radii.push(src.radii[p]);
    dst.opacities.push(src.opacities[p]);
    dst.vertex_colors.push(src.vertex_colors[p]);
    dst.rotations.push(src.rotations[p]);
    dst.miter_angles.push(src.miter_angles[p]);
    if has_w {
        dst.weights.push(src.weights[p].clone());
    }
}

fn push_point_lerp(src: &GpDrawing, a: usize, b: usize, t: f32, has_w: bool, dst: &mut GpDrawing) {
    let lerp = |x: f32, y: f32| x + (y - x) * t;
    dst.positions.push([
        lerp(src.positions[a][0], src.positions[b][0]),
        lerp(src.positions[a][1], src.positions[b][1]),
        lerp(src.positions[a][2], src.positions[b][2]),
    ]);
    dst.radii.push(lerp(src.radii[a], src.radii[b]));
    dst.opacities.push(lerp(src.opacities[a], src.opacities[b]));
    dst.vertex_colors.push([
        lerp(src.vertex_colors[a][0], src.vertex_colors[b][0]),
        lerp(src.vertex_colors[a][1], src.vertex_colors[b][1]),
        lerp(src.vertex_colors[a][2], src.vertex_colors[b][2]),
        lerp(src.vertex_colors[a][3], src.vertex_colors[b][3]),
    ]);
    dst.rotations.push(lerp(src.rotations[a], src.rotations[b]));
    dst.miter_angles
        .push(lerp(src.miter_angles[a], src.miter_angles[b]));
    if has_w {
        let mut merged: BTreeMap<u32, f32> = BTreeMap::new();
        for &(id, w) in &src.weights[a] {
            *merged.entry(id).or_default() += w * (1.0 - t);
        }
        for &(id, w) in &src.weights[b] {
            *merged.entry(id).or_default() += w * t;
        }
        dst.weights.push(merged.into_iter().collect());
    }
}

#[allow(clippy::too_many_arguments)]
fn smooth_drawing(
    d: &mut GpDrawing,
    mask: &[bool],
    weights: &[f32],
    mod_loc: bool,
    mod_str: bool,
    mod_thick: bool,
    mod_uv: bool,
    keep_shape: bool,
    smooth_ends: bool,
    factor: f32,
    iterations: usize,
) {
    let smooth_f32 = |slice: &mut [f32], ws: &[f32], cyc: bool, k: f32| {
        let n = slice.len();
        if n < 3 {
            return;
        }
        let orig = slice.to_vec();
        for i in 0..n {
            if !cyc && !smooth_ends && (i == 0 || i + 1 == n) {
                continue;
            }
            let prev = if i == 0 {
                if cyc { orig[n - 1] } else { orig[0] }
            } else {
                orig[i - 1]
            };
            let next = if i + 1 == n {
                if cyc { orig[0] } else { orig[n - 1] }
            } else {
                orig[i + 1]
            };
            let avg = 0.5 * (prev + next);
            slice[i] = orig[i] + (avg - orig[i]) * (k * ws[i]);
        }
    };
    let smooth_v3 = |slice: &mut [[f32; 3]], ws: &[f32], cyc: bool, k: f32| {
        let n = slice.len();
        if n < 3 {
            return;
        }
        let orig = slice.to_vec();
        for i in 0..n {
            if !cyc && !smooth_ends && (i == 0 || i + 1 == n) {
                continue;
            }
            let prev = if i == 0 {
                if cyc { orig[n - 1] } else { orig[0] }
            } else {
                orig[i - 1]
            };
            let next = if i + 1 == n {
                if cyc { orig[0] } else { orig[n - 1] }
            } else {
                orig[i + 1]
            };
            let f = k * ws[i];
            for c in 0..3 {
                let avg = 0.5 * (prev[c] + next[c]);
                slice[i][c] = orig[i][c] + (avg - orig[i][c]) * f;
            }
        }
    };

    let lambda = factor.clamp(0.0, 1.0) * 0.5;
    let mu = -lambda * 1.02;
    for (c, &ok) in mask.iter().enumerate() {
        if !ok {
            continue;
        }
        let range = d.curve_range(c);
        let cyc = d.cyclic[c] && range.len() > 2;
        let ws = &weights[range.clone()];
        for _ in 0..iterations {
            if mod_loc {
                smooth_v3(&mut d.positions[range.clone()], ws, cyc, lambda);
                if keep_shape {
                    smooth_v3(&mut d.positions[range.clone()], ws, cyc, mu);
                }
            }
            if mod_str {
                smooth_f32(&mut d.opacities[range.clone()], ws, cyc, lambda);
            }
            if mod_thick {
                smooth_f32(&mut d.radii[range.clone()], ws, cyc, lambda);
            }
            if mod_uv {
                smooth_f32(&mut d.rotations[range.clone()], ws, cyc, lambda);
            }
        }
    }
}

fn append_transformed_curves(
    d: &mut GpDrawing,
    src_curves: &[usize],
    xf: Mat4,
    mat_override: Option<i32>,
    fill_id_offset: i32,
) {
    let has_w = d.weights.len() == d.point_count();
    let has_hl = d
        .handle_left
        .as_ref()
        .is_some_and(|v| v.len() == d.point_count());
    let has_hr = d
        .handle_right
        .as_ref()
        .is_some_and(|v| v.len() == d.point_count());
    let scale_fac = (Mat3::from_mat4(xf) * Vec3::splat(FRAC_1_SQRT_3)).length();
    for &c in src_curves {
        let range = d.curve_range(c);
        for p in range {
            let pos = xf.transform_point3(Vec3::from(d.positions[p])).to_array();
            let rad = (d.radii[p] * scale_fac).max(0.0);
            let op = d.opacities[p];
            let vc = d.vertex_colors[p];
            let rot = d.rotations[p];
            let ma = d.miter_angles[p];
            d.positions.push(pos);
            d.radii.push(rad);
            d.opacities.push(op);
            d.vertex_colors.push(vc);
            d.rotations.push(rot);
            d.miter_angles.push(ma);
            if has_w {
                let w = d.weights[p].clone();
                d.weights.push(w);
            }
            if has_hl && let Some(hl) = &mut d.handle_left {
                let v = xf.transform_point3(Vec3::from(hl[p])).to_array();
                hl.push(v);
            }
            if has_hr && let Some(hr) = &mut d.handle_right {
                let v = xf.transform_point3(Vec3::from(hr[p])).to_array();
                hr.push(v);
            }
        }
        d.curve_offsets.push(d.positions.len());
        let ct = d.curve_types[c];
        let res = d.resolutions[c];
        let cyc = d.cyclic[c];
        let mi = mat_override.unwrap_or(d.material_indices[c]);
        let fc = d.fill_colors[c];
        let fo = d.fill_opacities[c];
        let fid = if d.fill_ids[c] != 0 {
            d.fill_ids[c].saturating_add(fill_id_offset)
        } else {
            0
        };
        let hs = d.hide_stroke[c];
        let fg = d.is_fill_guide[c];
        let it = d.init_times[c];
        let sc = d.start_caps[c];
        let ec = d.end_caps[c];
        let ar = d.aspect_ratios[c];
        let sf = d.softness[c];
        let us = d.u_scales[c];
        let ut = d.u_translations[c];
        let uvr = d.uv_rotations[c];
        let uvt = d.uv_translations[c];
        let uvs = d.uv_scales[c];
        d.curve_types.push(ct);
        d.resolutions.push(res);
        d.cyclic.push(cyc);
        d.material_indices.push(mi);
        d.fill_colors.push(fc);
        d.fill_opacities.push(fo);
        d.fill_ids.push(fid);
        d.hide_stroke.push(hs);
        d.is_fill_guide.push(fg);
        d.init_times.push(it);
        d.start_caps.push(sc);
        d.end_caps.push(ec);
        d.aspect_ratios.push(ar);
        d.softness.push(sf);
        d.u_scales.push(us);
        d.u_translations.push(ut);
        d.uv_rotations.push(uvr);
        d.uv_translations.push(uvt);
        d.uv_scales.push(uvs);
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_array(
    o: &Object,
    mod_name: &str,
    d: &mut GpDrawing,
    mask: &[bool],
    count: usize,
    use_offset: bool,
    use_relative: bool,
    use_ob_offset: bool,
    uniform_random_scale: bool,
    offset: [f32; 3],
    shift: [f32; 3],
    rnd_offset: [f32; 3],
    rnd_rot: [f32; 3],
    rnd_scale: [f32; 3],
    seed: i32,
    mat_rpl: i32,
    target_ob: u64,
    ob_world: Mat4,
    worlds: &HashMap<u64, Mat4>,
) {
    let selected: Vec<usize> = mask
        .iter()
        .enumerate()
        .filter_map(|(i, &ok)| ok.then_some(i))
        .collect();
    if selected.is_empty() {
        return;
    }
    let size = if use_relative {
        let mut mn = Vec3::splat(f32::INFINITY);
        let mut mx = Vec3::splat(f32::NEG_INFINITY);
        for &c in &selected {
            for p in d.curve_range(c) {
                let v = Vec3::from(d.positions[p]);
                mn = mn.min(v);
                mx = mx.max(v);
            }
        }
        if mn.is_finite() && mx.is_finite() {
            (mx - mn).max(Vec3::splat(0.01))
        } else {
            Vec3::ZERO
        }
    } else {
        Vec3::ZERO
    };
    let ob_step = if use_ob_offset && target_ob != 0 {
        worlds.get(&target_ob).map(|tw| ob_world.inverse() * *tw)
    } else {
        None
    };
    let has_rand = rnd_offset != [0.0; 3] || rnd_rot != [0.0; 3] || rnd_scale != [0.0; 3];
    let base_seed = (seed as u32)
        .wrapping_add(bli_hash_string(&o.name))
        .wrapping_add(bli_hash_string(mod_name));
    let max_fid = d.fill_ids.iter().copied().max().unwrap_or(0).max(0) + 1;
    let mat_override = (mat_rpl > 0).then_some(mat_rpl - 1);

    let mut current = Mat4::IDENTITY;
    for elem in 1..count {
        let mut step = Mat4::IDENTITY;
        if use_offset {
            step = Mat4::from_translation(Vec3::from(offset) * elem as f32);
        }
        if let Some(om) = ob_step {
            current *= om;
            if use_offset {
                current = Mat4::from_translation(Vec3::from(offset)) * current;
            }
        } else {
            current = step;
        }
        let mut xf = current;
        if use_relative {
            let rel = size * Vec3::from(shift) * elem as f32;
            xf.w_axis += rel.extend(0.0);
        }
        if has_rand {
            let r =
                |k: u32| bli_hash_int_01(base_seed.wrapping_add(elem as u32 * 31 + k)) * 2.0 - 1.0;
            let rs = if uniform_random_scale {
                let s = r(6);
                [
                    1.0 + rnd_scale[0] * s,
                    1.0 + rnd_scale[1] * s,
                    1.0 + rnd_scale[2] * s,
                ]
            } else {
                [
                    1.0 + rnd_scale[0] * r(6),
                    1.0 + rnd_scale[1] * r(7),
                    1.0 + rnd_scale[2] * r(8),
                ]
            };
            xf *= loc_rot_scale(
                [
                    rnd_offset[0] * r(0),
                    rnd_offset[1] * r(1),
                    rnd_offset[2] * r(2),
                ],
                [rnd_rot[0] * r(3), rnd_rot[1] * r(4), rnd_rot[2] * r(5)],
                rs,
            );
        }
        append_transformed_curves(
            d,
            &selected,
            xf,
            mat_override,
            max_fid.saturating_mul(elem as i32),
        );
    }
}

fn apply_mirror(
    d: &mut GpDrawing,
    mask: &[bool],
    mirror_ob: u64,
    axes: [bool; 3],
    ob_world: Mat4,
    worlds: &HashMap<u64, Mat4>,
) {
    let mut selected: Vec<usize> = mask
        .iter()
        .enumerate()
        .filter_map(|(i, &ok)| ok.then_some(i))
        .collect();
    if selected.is_empty() {
        return;
    }
    let to_mir = if mirror_ob != 0
        && let Some(mw) = worlds.get(&mirror_ob)
        && mw.determinant().abs() > 1e-12
    {
        Some((ob_world.inverse() * *mw, mw.inverse() * ob_world))
    } else {
        None
    };
    for (axis, &enabled) in axes.iter().enumerate() {
        if !enabled {
            continue;
        }
        let mut s = [1.0f32; 3];
        s[axis] = -1.0;
        let flip = Mat4::from_scale(Vec3::from(s));
        let xf = match to_mir {
            Some((from_m, to_m)) => from_m * flip * to_m,
            None => flip,
        };
        let before = d.curve_count();
        let max_fid = d.fill_ids.iter().copied().max().unwrap_or(0).max(0) + 1;
        append_transformed_curves(d, &selected, xf, None, max_fid);
        let after = d.curve_count();
        selected.extend(before..after);
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_armature(
    blend: &Blend<'_>,
    gp: &GreasePencil,
    d: &mut GpDrawing,
    mask: &[bool],
    inf_weights: &[f32],
    arm_old: u64,
    ob_world: Mat4,
    worlds: &HashMap<u64, Mat4>,
    poses: &HashMap<u64, rigs::Pose>,
) {
    if d.weights.len() != d.point_count() || gp.vertex_group_names.is_empty() {
        return;
    }
    let Some(arm_ob) = blend.get(arm_old) else {
        return;
    };
    let arm_data = arm_ob.ptr("data");
    let Some(armature) = blend.armatures().find(|a| a.old == arm_data) else {
        return;
    };
    let arm_world = worlds
        .get(&arm_old)
        .copied()
        .or_else(|| poses.get(&arm_old).map(|p| p.world))
        .or_else(|| {
            blend
                .object_world(arm_old)
                .map(|m| Mat4::from_cols_array_2d(&m))
        })
        .unwrap_or(Mat4::IDENTITY);
    if arm_world.determinant().abs() < 1e-12 {
        return;
    }
    let ob_to_arm = arm_world.inverse() * ob_world;
    let arm_to_ob = ob_world.inverse() * arm_world;

    // Map vertex group index -> object-space bone deform matrix.
    let mut group_mats: Vec<Option<Mat4>> = Vec::with_capacity(gp.vertex_group_names.len());
    for name in &gp.vertex_group_names {
        let mat = armature.bone(name).and_then(|bone| {
            // `BONE_NO_DEFORM = 1 << 12`
            if (bone.flag & (1 << 12)) != 0 {
                return None;
            }
            let rest = Mat4::from_cols_array_2d(&bone.rest);
            if rest.determinant().abs() < 1e-12 {
                return None;
            }
            let pose_mat = bone_pose_matrix(blend, arm_old, name, poses)?;
            Some(arm_to_ob * (pose_mat * rest.inverse()) * ob_to_arm)
        });
        group_mats.push(mat);
    }
    if group_mats.iter().all(Option::is_none) {
        return;
    }

    for (c, &ok) in mask.iter().enumerate() {
        if !ok {
            continue;
        }
        for p in d.curve_range(c) {
            let iw = inf_weights[p].clamp(0.0, 1.0);
            if iw <= 0.0 {
                continue;
            }
            let orig = Vec3::from(d.positions[p]);
            let mut accum = Vec3::ZERO;
            let mut total_w = 0.0f32;
            for &(gid, w) in &d.weights[p] {
                if w <= 0.0 {
                    continue;
                }
                if let Some(Some(bm)) = group_mats.get(gid as usize) {
                    accum += bm.transform_point3(orig) * w;
                    total_w += w;
                }
            }
            if total_w > 1e-8 {
                let skinned = accum / total_w;
                d.positions[p] = orig.lerp(skinned, iw).to_array();
            }
        }
    }
}

// --- Curve-type evaluation (Poly / Catmull-Rom / Bezier) ---

fn evaluate_curve_types(src: &GpDrawing) -> GpDrawing {
    let needs_eval = src
        .curve_types
        .iter()
        .any(|&t| t == CURVE_TYPE_CATMULL_ROM || t == CURVE_TYPE_BEZIER);
    if !needs_eval {
        return src.clone();
    }
    let mut out = GpDrawing {
        old: src.old,
        curve_offsets: vec![0],
        curve_types: vec![1; src.curve_count()],
        resolutions: src.resolutions.clone(),
        cyclic: src.cyclic.clone(),
        material_indices: src.material_indices.clone(),
        fill_colors: src.fill_colors.clone(),
        fill_opacities: src.fill_opacities.clone(),
        fill_ids: src.fill_ids.clone(),
        has_fill_id_attr: src.has_fill_id_attr,
        hide_stroke: src.hide_stroke.clone(),
        has_hide_stroke_attr: src.has_hide_stroke_attr,
        is_fill_guide: src.is_fill_guide.clone(),
        init_times: src.init_times.clone(),
        start_caps: src.start_caps.clone(),
        end_caps: src.end_caps.clone(),
        aspect_ratios: src.aspect_ratios.clone(),
        softness: src.softness.clone(),
        u_scales: src.u_scales.clone(),
        u_translations: src.u_translations.clone(),
        uv_rotations: src.uv_rotations.clone(),
        uv_translations: src.uv_translations.clone(),
        uv_scales: src.uv_scales.clone(),
        ..GpDrawing::default()
    };
    for c in 0..src.curve_count() {
        let range = src.curve_range(c);
        let n = range.len();
        let ct = src.curve_types[c];
        let res = src.resolutions[c].max(1) as usize;
        let cyc = src.cyclic[c] && n > 2;
        if n < 2 || res <= 1 || (ct != CURVE_TYPE_CATMULL_ROM && ct != CURVE_TYPE_BEZIER) {
            for p in range {
                push_point_copy(src, p, false, &mut out);
            }
            out.curve_offsets.push(out.positions.len());
            continue;
        }
        let segs = if cyc { n } else { n - 1 };
        if ct == CURVE_TYPE_CATMULL_ROM {
            let pt = |idx: isize| -> Vec3 {
                let i = if cyc {
                    idx.rem_euclid(n as isize) as usize
                } else {
                    idx.clamp(0, n as isize - 1) as usize
                };
                Vec3::from(src.positions[range.start + i])
            };
            for s in 0..segs {
                let p0 = pt(s as isize - 1);
                let p1 = pt(s as isize);
                let p2 = pt(s as isize + 1);
                let p3 = pt(s as isize + 2);
                let a = range.start + s;
                let b = range.start + (s + 1) % n;
                for k in 0..res {
                    let t = k as f32 / res as f32;
                    push_point_lerp(src, a, b, t, false, &mut out);
                    let pos = catmull_rom(p0, p1, p2, p3, t);
                    *out.positions.last_mut().unwrap() = pos.to_array();
                }
            }
            if !cyc {
                push_point_copy(src, range.end - 1, false, &mut out);
            }
        } else if let (Some(hl), Some(hr)) = (&src.handle_left, &src.handle_right) {
            for s in 0..segs {
                let a = range.start + s;
                let b = range.start + (s + 1) % n;
                let p0 = Vec3::from(src.positions[a]);
                let p1 = Vec3::from(hr[a]);
                let p2 = Vec3::from(hl[b]);
                let p3 = Vec3::from(src.positions[b]);
                for k in 0..res {
                    let t = k as f32 / res as f32;
                    let u = 1.0 - t;
                    let pos = p0 * (u * u * u)
                        + p1 * (3.0 * u * u * t)
                        + p2 * (3.0 * u * t * t)
                        + p3 * (t * t * t);
                    push_point_lerp(src, a, b, t, false, &mut out);
                    *out.positions.last_mut().unwrap() = pos.to_array();
                }
            }
            if !cyc {
                push_point_copy(src, range.end - 1, false, &mut out);
            }
        } else {
            for p in range {
                push_point_copy(src, p, false, &mut out);
            }
        }
        out.curve_offsets.push(out.positions.len());
    }
    out
}

#[inline]
fn catmull_rom(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t: f32) -> Vec3 {
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
}

// --- Layer triangulation (fills + camera-facing ribbons) ---

#[allow(clippy::too_many_arguments)]
fn triangulate_layer(
    d: &GpDrawing,
    al: &ActiveLayer<'_>,
    styles: &[GpMaterialStyle],
    use_attr_sf: bool,
    stroke_order_3d: bool,
    base_slot: usize,
    depth_step: f32,
    ob_world: Mat4,
    radius_world_scale: f32,
    cam: CameraView,
) -> LayerMesh {
    let mut out = LayerMesh::default();
    let layer_to_world = ob_world * al.layer_to_ob;
    let layer_opacity = al.layer.opacity;
    let blend_mode = al.layer.blend_mode;
    let use_lights = al.use_lights;

    // Pre-transform all points to world space (and keep object-space for fill UVs).
    let ob_pts: Vec<Vec3> = d
        .positions
        .iter()
        .map(|&p| al.layer_to_ob.transform_point3(Vec3::from(p)))
        .collect();
    let world_pts: Vec<Vec3> = d
        .positions
        .iter()
        .map(|&p| layer_to_world.transform_point3(Vec3::from(p)))
        .collect();

    // Group multi-contour fills by `fill_id` (Blender 5.1.24+).
    let mut fill_groups: HashMap<i32, Vec<usize>> = HashMap::new();
    let mut rendered_fill_ids: HashSet<i32> = HashSet::new();
    if use_attr_sf || d.has_fill_id_attr {
        for c in 0..d.curve_count() {
            let fid = d.fill_ids[c];
            if fid != 0 && !d.is_fill_guide[c] {
                fill_groups.entry(fid).or_default().push(c);
            }
        }
    }

    for c in 0..d.curve_count() {
        let range = d.curve_range(c);
        if range.is_empty() || d.is_fill_guide[c] {
            continue;
        }
        let mat_idx = (d.material_indices[c].max(0) as usize).min(styles.len() - 1);
        let style = &styles[mat_idx];
        if style.hide {
            continue;
        }

        let (show_stroke, fill_curves): (bool, Option<Vec<usize>>) = if use_attr_sf {
            let ss = !d.hide_stroke[c];
            let fid = d.fill_ids[c];
            let fc = if fid != 0 && rendered_fill_ids.insert(fid) {
                fill_groups.get(&fid).cloned()
            } else {
                None
            };
            (ss, fc)
        } else {
            let ss = style.show_stroke && !d.hide_stroke[c];
            let fc = if d.has_fill_id_attr {
                let fid = d.fill_ids[c];
                if fid != 0 && rendered_fill_ids.insert(fid) {
                    fill_groups.get(&fid).cloned()
                } else {
                    None
                }
            } else if style.show_fill {
                Some(vec![c])
            } else {
                None
            };
            (ss, fc)
        };

        let fill_slot = base_slot + c * 2;
        let stroke_slot = fill_slot + 1;

        if let Some(curves) = fill_curves {
            let offset = if stroke_order_3d {
                0.0
            } else {
                fill_slot as f32 * depth_step
            };
            emit_fill(
                d,
                c,
                &curves,
                &ob_pts,
                &world_pts,
                style,
                layer_opacity,
                use_lights,
                blend_mode,
                offset,
                cam,
                &mut out,
            );
        }

        if show_stroke {
            let offset = if stroke_order_3d {
                // Separate a stroke from its own coplanar fill without altering 3D order.
                depth_step.max(1e-5)
            } else {
                stroke_slot as f32 * depth_step
            };
            emit_stroke(
                d,
                c,
                &world_pts[range],
                style,
                layer_opacity,
                use_lights,
                blend_mode,
                radius_world_scale,
                offset,
                cam,
                &mut out,
            );
        }
    }

    out
}

#[inline]
fn apply_depth_offset(p: Vec3, offset: f32, cam: CameraView) -> Vec3 {
    if offset == 0.0 {
        return p;
    }
    let to_cam = cam.to_camera(p);
    let clamped = if cam.ortho {
        offset
    } else {
        offset.min(cam.distance(p) * 0.5)
    };
    p + to_cam * clamped
}

#[inline]
fn mix_rgb(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let t = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

#[allow(clippy::too_many_arguments)]
fn emit_fill(
    d: &GpDrawing,
    first_curve: usize,
    curves: &[usize],
    ob_pts: &[Vec3],
    world_pts: &[Vec3],
    style: &GpMaterialStyle,
    layer_opacity: f32,
    use_lights: bool,
    blend_mode: GpBlendMode,
    depth_offset: f32,
    cam: CameraView,
    out: &mut LayerMesh,
) {
    let mut fill_a = if style.fill_style == GpFillStyle::Gradient {
        1.0
    } else {
        style.fill_rgba[3]
    };
    let f_op = d.fill_opacities[first_curve];
    fill_a *= f_op;
    if f_op > 1.0 {
        fill_a += f_op - 1.0;
    }
    let alpha = (fill_a.clamp(0.0, 1.0) * layer_opacity).clamp(0.0, 1.0);
    if alpha <= 1e-6 {
        return;
    }

    let fc = if style.fill_holdout {
        [0.0; 4]
    } else {
        d.fill_colors[first_curve]
    };
    let rgb = mix_rgb(
        [style.fill_rgba[0], style.fill_rgba[1], style.fill_rgba[2]],
        [fc[0], fc[1], fc[2]],
        fc[3],
    );
    let rgba = [rgb[0], rgb[1], rgb[2], alpha];

    let (kind, can_be_opaque) = match style.fill_style {
        GpFillStyle::Texture if style.fill_image != 0 => (
            GpShaderKind::Textured {
                image_old: style.fill_image,
                mix_tex_bits: canon_bits(1.0 - style.mix_factor),
                clamp: style.tex_clamp,
            },
            false,
        ),
        GpFillStyle::Gradient => {
            let ramp = style
                .gradient
                .clone()
                .filter(|r| !r.stops.is_empty())
                .unwrap_or_else(|| ColorRamp {
                    old: 0,
                    name: String::new(),
                    storage_old: 0,
                    interpolation: 0,
                    hue_interpolation: 0,
                    color_mode: 0,
                    active: 0,
                    stops: vec![
                        RampStop {
                            position: 0.0,
                            pos: 0.0,
                            color: style.fill_rgba,
                        },
                        RampStop {
                            position: 1.0,
                            pos: 1.0,
                            color: style.mix_rgba,
                        },
                    ],
                });
            let ramp_opaque = ramp.stops.iter().all(|s| s.color[3] >= OPAQUE_EPS);
            (
                GpShaderKind::Gradient {
                    radial: style.gradient_type == GpGradientType::Radial,
                    ramp,
                },
                ramp_opaque,
            )
        }
        _ => (GpShaderKind::Solid, true),
    };
    let opaque = can_be_opaque && alpha >= OPAQUE_EPS && blend_mode == GpBlendMode::Regular;
    let shader_idx = out.intern_shader(GpShaderSpec::new(use_lights, opaque, blend_mode, kind));

    // Gather contours with >= 3 points.
    let mut rings: Vec<Vec<usize>> = Vec::with_capacity(curves.len());
    for &ci in curves {
        let r = d.curve_range(ci);
        if r.len() >= 3 {
            rings.push(r.collect());
        }
    }
    if rings.is_empty() {
        return;
    }

    let (tri_verts, tris) = if rings.len() == 1 {
        let ring = &rings[0];
        let mut local_tris = Vec::new();
        if ba_data_abi::blend::triangulate::triangles(
            ring.len(),
            |i| world_pts[ring[i]].to_array(),
            &mut local_tris,
        )
        .is_err()
        {
            return;
        }
        (ring.clone(), local_tris)
    } else {
        triangulate_multi_contour(&rings, world_pts)
    };
    if tris.is_empty() {
        return;
    }

    // Compute fill UV basis from the first curve in object space.
    let first_range = d.curve_range(first_curve);
    let (uv_origin, uv_u, uv_v) = fill_uv_basis(&ob_pts[first_range]);
    let curve_uv_rot = d.uv_rotations[first_curve];
    let curve_uv_tr = d.uv_translations[first_curve];
    let curve_uv_sc = d.uv_scales[first_curve];
    let (mat_rs, mat_ofs) = gp_uv_transform(
        style.texture_offset,
        style.texture_scale,
        style.texture_angle,
    );

    let mut emitted = Vec::with_capacity(tri_verts.len());
    for &pi in &tri_verts {
        let wp = apply_depth_offset(world_pts[pi], depth_offset, cam);
        let n = cam.to_camera(wp);
        let rel = ob_pts[pi] - uv_origin;
        let mut u = rel.dot(uv_u) * curve_uv_sc[0] + curve_uv_tr[0];
        let mut v = rel.dot(uv_v) * curve_uv_sc[1] + curve_uv_tr[1];
        if curve_uv_rot != 0.0 {
            let (s, c) = curve_uv_rot.sin_cos();
            (u, v) = (u * c - v * s, u * s + v * c);
        }
        let uv = [
            mat_rs[0][0] * u + mat_rs[1][0] * v + mat_ofs[0],
            mat_rs[0][1] * u + mat_rs[1][1] * v + mat_ofs[1],
        ];
        emitted.push(out.push_vert(wp, n, rgba, uv));
    }

    for [a, b, c] in tris {
        let pa = world_pts[tri_verts[a]];
        let to_cam = cam.to_camera(pa);
        out.push_tri(emitted[a], emitted[b], emitted[c], to_cam, shader_idx);
    }
}

fn fill_uv_basis(pts: &[Vec3]) -> (Vec3, Vec3, Vec3) {
    if pts.is_empty() {
        return (Vec3::ZERO, Vec3::X, Vec3::Z);
    }
    let mut mn = Vec3::splat(f32::INFINITY);
    let mut mx = Vec3::splat(f32::NEG_INFINITY);
    for &p in pts {
        mn = mn.min(p);
        mx = mx.max(p);
    }
    let center = (mn + mx) * 0.5;
    let raw: Vec<[f32; 3]> = pts.iter().map(|p| p.to_array()).collect();
    let n = curve_plane_normal(&raw);
    let u = if pts.len() >= 2 && (pts[1] - pts[0]).length_squared() > 1e-12 {
        let t = (pts[1] - pts[0]).normalize();
        (t - n * t.dot(n)).normalize_or(Vec3::X)
    } else {
        let up = if n.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
        up.cross(n).normalize_or(Vec3::X)
    };
    let v = n.cross(u).normalize_or(Vec3::Z);
    (center, u, v)
}

fn gp_uv_transform(ofs: [f32; 2], scale: [f32; 2], rot: f32) -> ([[f32; 2]; 2], [f32; 2]) {
    let sx = if scale[0].abs() > 1e-6 {
        1.0 / scale[0]
    } else {
        1.0
    };
    let sy = if scale[1].abs() > 1e-6 {
        1.0 / scale[1]
    } else {
        1.0
    };
    let m = Mat4::from_translation(Vec3::new(0.5, 0.5, 0.0))
        * Mat4::from_scale(Vec3::new(sx, sy, 1.0))
        * Mat4::from_rotation_z(-rot)
        * Mat4::from_translation(Vec3::new(ofs[0], ofs[1], 0.0));
    let cols = m.to_cols_array_2d();
    (
        [[cols[0][0], cols[0][1]], [cols[1][0], cols[1][1]]],
        [cols[3][0], cols[3][1]],
    )
}

/// Triangulate multiple contours sharing a `fill_id` (outer rings + holes)
/// using Eberly's rightmost-vertex hole-bridging followed by ear-clipping.
fn triangulate_multi_contour(
    rings: &[Vec<usize>],
    world_pts: &[Vec3],
) -> (Vec<usize>, Vec<[usize; 3]>) {
    // Choose projection plane from the contour with largest Newell area.
    let mut best_n = Vec3::NEG_Y;
    let mut best_area = -1.0f32;
    for ring in rings {
        let mut area = Vec3::ZERO;
        let o = world_pts[ring[0]];
        for i in 1..ring.len() - 1 {
            area += (world_pts[ring[i]] - o).cross(world_pts[ring[i + 1]] - o);
        }
        let l = area.length();
        if l > best_area {
            best_area = l;
            if l > 1e-12 {
                best_n = area / l;
            }
        }
    }
    let ref_up = if best_n.z.abs() < 0.9 {
        Vec3::Z
    } else {
        Vec3::X
    };
    let u_axis = ref_up.cross(best_n).normalize_or(Vec3::X);
    let v_axis = best_n.cross(u_axis).normalize_or(Vec3::Z);
    let origin = world_pts[rings[0][0]];
    let proj = |pi: usize| -> Vec2 {
        let d = world_pts[pi] - origin;
        Vec2::new(d.dot(u_axis), d.dot(v_axis))
    };

    let proj_rings: Vec<Vec<(usize, Vec2)>> = rings
        .iter()
        .map(|r| r.iter().map(|&pi| (pi, proj(pi))).collect())
        .collect();

    // Classify each ring's nesting depth (even = outer, odd = hole).
    let mut depths = vec![0usize; proj_rings.len()];
    for (i, ri) in proj_rings.iter().enumerate() {
        let sample = ri[0].1;
        for (j, rj) in proj_rings.iter().enumerate() {
            if i != j && point_in_ring_2d(sample, rj) {
                depths[i] += 1;
            }
        }
    }

    let mut out_verts = Vec::new();
    let mut out_tris = Vec::new();

    for (oi, outer_raw) in proj_rings.iter().enumerate() {
        if !depths[oi].is_multiple_of(2) {
            continue;
        }
        let mut outer = outer_raw.clone();
        if signed_area_2d(&outer) < 0.0 {
            outer.reverse();
        }
        // Collect immediate child holes.
        let mut holes: Vec<Vec<(usize, Vec2)>> = Vec::new();
        for (hi, hole_raw) in proj_rings.iter().enumerate() {
            if depths[hi] == depths[oi] + 1 && point_in_ring_2d(hole_raw[0].1, &outer) {
                let mut h = hole_raw.clone();
                if signed_area_2d(&h) > 0.0 {
                    h.reverse();
                }
                holes.push(h);
            }
        }
        // Sort holes by descending rightmost X.
        holes.sort_by(|a, b| {
            let ax = a.iter().map(|p| p.1.x).fold(f32::NEG_INFINITY, f32::max);
            let bx = b.iter().map(|p| p.1.x).fold(f32::NEG_INFINITY, f32::max);
            bx.total_cmp(&ax)
        });
        for hole in holes {
            bridge_hole_into_outer(&mut outer, &hole);
        }
        let local = ear_clip_bridged_2d(&outer);
        if !local.is_empty() {
            let base = out_verts.len();
            out_verts.extend(outer.iter().map(|&(pi, _)| pi));
            for [a, b, c] in local {
                out_tris.push([base + a, base + b, base + c]);
            }
        }
    }

    (out_verts, out_tris)
}

/// Ear-clip a CCW 2D polygon that may contain coincident bridge vertices
/// (from `bridge_hole_into_outer`). Coincident copies of the ear's own
/// corners are excluded from the point-in-triangle occupancy test so valid
/// ears adjacent to a hole bridge are never falsely rejected.
fn ear_clip_bridged_2d(poly: &[(usize, Vec2)]) -> Vec<[usize; 3]> {
    let count = poly.len();
    if count < 3 {
        return Vec::new();
    }
    let pt = |i: usize| -> [f64; 2] { [f64::from(poly[i].1.x), f64::from(poly[i].1.y)] };
    let cross = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| -> f64 {
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    };
    let same = |a: [f64; 2], b: [f64; 2]| -> bool {
        (a[0] - b[0]).abs() <= 1e-12 && (a[1] - b[1]).abs() <= 1e-12
    };
    let mut ring: Vec<usize> = (0..count)
        .filter(|&i| !same(pt(i), pt((i + 1) % count)))
        .collect();
    let mut out = Vec::with_capacity(ring.len().saturating_sub(2));
    let mut cursor = 0usize;
    while ring.len() > 3 {
        let n = ring.len();
        let mut ear = None;
        let mut fallback = None;
        for j in 0..n {
            let i = (cursor + j) % n;
            let (a, b, c) = (ring[(i + n - 1) % n], ring[i], ring[(i + 1) % n]);
            let (pa, pb, pc) = (pt(a), pt(b), pt(c));
            let w = cross(pa, pb, pc);
            if w <= 1e-12 {
                if w.abs() <= 1e-12 && fallback.is_none() {
                    fallback = Some(i);
                }
                continue;
            }
            let occupied = ring.iter().any(|&q| {
                if q == a || q == b || q == c {
                    return false;
                }
                let pq = pt(q);
                if same(pq, pa) || same(pq, pb) || same(pq, pc) {
                    return false;
                }
                cross(pa, pb, pq) >= -1e-12
                    && cross(pb, pc, pq) >= -1e-12
                    && cross(pc, pa, pq) >= -1e-12
            });
            if !occupied {
                ear = Some(i);
                break;
            }
        }
        let i = ear.or(fallback).unwrap_or(cursor % n);
        let (a, b, c) = (ring[(i + n - 1) % n], ring[i], ring[(i + 1) % n]);
        if cross(pt(a), pt(b), pt(c)) > 1e-12 {
            out.push([a, b, c]);
        }
        ring.remove(i);
        cursor = i % (n - 1);
    }
    if let [a, b, c] = ring[..]
        && cross(pt(a), pt(b), pt(c)) > 1e-12
    {
        out.push([a, b, c]);
    }
    out
}

fn signed_area_2d(ring: &[(usize, Vec2)]) -> f32 {
    let n = ring.len();
    let mut a = 0.0f32;
    for i in 0..n {
        let p = ring[i].1;
        let q = ring[(i + 1) % n].1;
        a += p.x * q.y - q.x * p.y;
    }
    0.5 * a
}

fn point_in_ring_2d(pt: Vec2, ring: &[(usize, Vec2)]) -> bool {
    let mut inside = false;
    let n = ring.len();
    let mut j = n - 1;
    for i in 0..n {
        let pi = ring[i].1;
        let pj = ring[j].1;
        if (pi.y > pt.y) != (pj.y > pt.y) {
            let x_int = (pj.x - pi.x) * (pt.y - pi.y) / (pj.y - pi.y) + pi.x;
            if pt.x < x_int {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

fn bridge_hole_into_outer(outer: &mut Vec<(usize, Vec2)>, hole: &[(usize, Vec2)]) {
    if outer.is_empty() || hole.is_empty() {
        return;
    }
    let (h_idx, &(_, m)) = hole
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.1.x.total_cmp(&b.1.1.x))
        .unwrap();

    // Cast ray +X from `m` to find closest intersecting edge of `outer`.
    let n = outer.len();
    let mut best_x = f32::INFINITY;
    let mut best_edge = None;
    for i in 0..n {
        let a = outer[i].1;
        let b = outer[(i + 1) % n].1;
        if (a.y <= m.y && b.y >= m.y) || (b.y <= m.y && a.y >= m.y) {
            if (b.y - a.y).abs() < 1e-12 {
                continue;
            }
            let t = (m.y - a.y) / (b.y - a.y);
            let x = a.x + t * (b.x - a.x);
            if x >= m.x - 1e-6 && x < best_x {
                best_x = x;
                best_edge = Some(i);
            }
        }
    }
    let Some(ei) = best_edge else {
        return;
    };
    let a = outer[ei].1;
    let b = outer[(ei + 1) % n].1;
    let mut p_idx = if a.x >= b.x { ei } else { (ei + 1) % n };
    let isect = Vec2::new(best_x, m.y);
    let p = outer[p_idx].1;

    // Check if any outer vertex lies strictly inside triangle (m, isect, p).
    let mut min_tan = f32::INFINITY;
    for (i, &(_, r)) in outer.iter().enumerate() {
        if i == p_idx || r.x < m.x || r.x > p.x {
            continue;
        }
        if point_in_tri_2d(r, m, isect, p) {
            let tan = (r.y - m.y).abs() / (r.x - m.x).max(1e-9);
            if tan < min_tan {
                min_tan = tan;
                p_idx = i;
            }
        }
    }

    // Splice: outer[..=p_idx], hole[h_idx..], hole[..=h_idx], outer[p_idx..]
    let mut spliced = Vec::with_capacity(outer.len() + hole.len() + 2);
    spliced.extend_from_slice(&outer[..=p_idx]);
    for k in 0..=hole.len() {
        spliced.push(hole[(h_idx + k) % hole.len()]);
    }
    spliced.extend_from_slice(&outer[p_idx..]);
    *outer = spliced;
}

fn point_in_tri_2d(p: Vec2, a: Vec2, b: Vec2, c: Vec2) -> bool {
    let s = |u: Vec2, v: Vec2, w: Vec2| (u.x - w.x) * (v.y - w.y) - (v.x - w.x) * (u.y - w.y);
    let d1 = s(p, a, b);
    let d2 = s(p, b, c);
    let d3 = s(p, c, a);
    let has_neg = d1 < 0.0 || d2 < 0.0 || d3 < 0.0;
    let has_pos = d1 > 0.0 || d2 > 0.0 || d3 > 0.0;
    !(has_neg && has_pos)
}

#[derive(Clone, Copy)]
struct StrokePt {
    pos: Vec3,
    radius: f32,
    color: [f32; 4],
    rotation: f32,
    miter_angle: f32,
    u: f32,
}

#[allow(clippy::too_many_arguments)]
fn emit_stroke(
    d: &GpDrawing,
    curve: usize,
    world_slice: &[Vec3],
    style: &GpMaterialStyle,
    layer_opacity: f32,
    use_lights: bool,
    blend_mode: GpBlendMode,
    radius_world_scale: f32,
    depth_offset: f32,
    cam: CameraView,
    out: &mut LayerMesh,
) {
    if style.stroke_rgba[3] * layer_opacity <= 1e-6 {
        return;
    }
    let range = d.curve_range(curve);
    let u_scale = d.u_scales[curve];
    let u_trans = d.u_translations[curve];
    let mat_u_scale = if style.mode == GpMaterialMode::Line {
        500.0 / style.texture_pixsize.max(1e-4)
    } else {
        1.0
    };

    // Build deduplicated stroke points.
    let mut pts: Vec<StrokePt> = Vec::with_capacity(range.len());
    let mut accum_len = 0.0f32;
    let mut all_opaque = true;
    let mut any_visible = false;
    for (i, p_idx) in range.enumerate() {
        let pos = apply_depth_offset(world_slice[i], depth_offset, cam);
        let radius = (d.radii[p_idx].max(0.0)) * radius_world_scale;
        let vc = if style.stroke_holdout {
            [0.0; 4]
        } else {
            d.vertex_colors[p_idx]
        };
        let rgb = mix_rgb(
            [
                style.stroke_rgba[0],
                style.stroke_rgba[1],
                style.stroke_rgba[2],
            ],
            [vc[0], vc[1], vc[2]],
            vc[3],
        );
        let alpha = (style.stroke_rgba[3] * d.opacities[p_idx].clamp(0.0, 1.0) * layer_opacity)
            .clamp(0.0, 1.0);
        if alpha > 1e-6 && radius > 1e-8 {
            any_visible = true;
        }
        if alpha < OPAQUE_EPS {
            all_opaque = false;
        }
        if let Some(prev) = pts.last_mut() {
            let dist = (pos - prev.pos).length();
            if dist < 1e-7 {
                prev.radius = prev.radius.max(radius);
                continue;
            }
            accum_len += dist;
        }
        pts.push(StrokePt {
            pos,
            radius,
            color: [rgb[0], rgb[1], rgb[2], alpha],
            rotation: d.rotations[p_idx],
            miter_angle: d.miter_angles[p_idx],
            u: (accum_len * u_scale + u_trans) * mat_u_scale,
        });
    }
    if !any_visible || pts.is_empty() {
        return;
    }

    let (kind, can_be_opaque) =
        if style.stroke_style == GpStrokeStyle::Texture && style.stroke_image != 0 {
            (
                GpShaderKind::Textured {
                    image_old: style.stroke_image,
                    mix_tex_bits: canon_bits(1.0 - style.mix_stroke_factor),
                    clamp: false,
                },
                false,
            )
        } else {
            (GpShaderKind::Solid, true)
        };
    let opaque = can_be_opaque && all_opaque && blend_mode == GpBlendMode::Regular;
    let shader_idx = out.intern_shader(GpShaderSpec::new(use_lights, opaque, blend_mode, kind));

    let aspect = d.aspect_ratios[curve].clamp(0.01, 100.0);
    if matches!(style.mode, GpMaterialMode::Dot | GpMaterialMode::Square) {
        let is_dot = style.mode == GpMaterialMode::Dot;
        for pt in &pts {
            if pt.radius <= 1e-8 || pt.color[3] <= 1e-6 {
                continue;
            }
            emit_point_stamp(
                pt,
                is_dot,
                aspect,
                pt.rotation + style.alignment_rotation,
                cam,
                shader_idx,
                out,
            );
        }
        return;
    }

    let start_cap = d.start_caps[curve];
    let end_cap = d.end_caps[curve];
    if pts.len() == 1 {
        emit_point_stamp(
            &pts[0],
            start_cap == GpCapType::Round,
            aspect,
            pts[0].rotation,
            cam,
            shader_idx,
            out,
        );
        return;
    }

    let mut cyclic = d.cyclic[curve] && pts.len() > 2;
    if cyclic && (pts[0].pos - pts.last().unwrap().pos).length() < 1e-7 {
        pts.pop();
        cyclic = pts.len() > 2;
    }
    let n = pts.len();
    let seg_count = if cyclic { n } else { n - 1 };

    // Per-segment tangent, view-facing normal, and right-hand side vector.
    let mut seg_t = Vec::with_capacity(seg_count);
    let mut seg_n = Vec::with_capacity(seg_count);
    let mut seg_len = Vec::with_capacity(seg_count);
    let mut seg_v = Vec::with_capacity(seg_count);
    for s in 0..seg_count {
        let a = pts[s].pos;
        let b = pts[(s + 1) % n].pos;
        let delta = b - a;
        let len = delta.length();
        let t = delta / len.max(1e-12);
        let v = cam.to_camera((a + b) * 0.5);
        let mut side = t.cross(v);
        if side.length_squared() < 1e-10 {
            side = t.cross(cam.up);
            if side.length_squared() < 1e-10 {
                side = cam.right;
            }
        }
        seg_t.push(t);
        seg_n.push(side.normalize());
        seg_len.push(len);
        seg_v.push(v);
    }

    // Per-segment start/end left (-n) and right (+n) positions.
    let mut start_l = vec![Vec3::ZERO; seg_count];
    let mut start_r = vec![Vec3::ZERO; seg_count];
    let mut end_l = vec![Vec3::ZERO; seg_count];
    let mut end_r = vec![Vec3::ZERO; seg_count];
    for s in 0..seg_count {
        let a = &pts[s];
        let b = &pts[(s + 1) % n];
        start_l[s] = a.pos - seg_n[s] * a.radius;
        start_r[s] = a.pos + seg_n[s] * a.radius;
        end_l[s] = b.pos - seg_n[s] * b.radius;
        end_r[s] = b.pos + seg_n[s] * b.radius;
    }

    // Interior (and cyclic) joins: compute shared inner miter to avoid
    // double-blending on semi-transparent strokes, and emit outer join fan.
    let join_start = if cyclic { 0 } else { 1 };
    let join_end = if cyclic { n } else { n - 1 };
    for (i, pt) in pts.iter().enumerate().take(join_end).skip(join_start) {
        let s0 = if i == 0 { seg_count - 1 } else { i - 1 };
        let s1 = i % seg_count;
        if pt.radius <= 1e-8 {
            continue;
        }
        let v = cam.to_camera(pt.pos);
        let t0 = seg_t[s0];
        let t1 = seg_t[s1];
        let n0 = seg_n[s0];
        let n1 = seg_n[s1];
        let turn = t0.cross(t1).dot(v);
        let dot_n = n0.dot(n1).clamp(-1.0, 1.0);
        if dot_n > 0.9999 {
            // Nearly collinear.
            continue;
        }
        // turn > 0 (left turn): outer is +n (right), inner is -n (left).
        let outer_sign = if turn >= 0.0 { 1.0 } else { -1.0 };
        let inner_sign = -outer_sign;
        let sum_n = n0 + n1;
        let (anchor, outer0, outer1) = if sum_n.length_squared() > 1e-6 {
            let m = sum_n.normalize();
            let cos_half = m.dot(n0).abs();
            let o0 = pt.pos + n0 * (outer_sign * pt.radius);
            let o1 = pt.pos + n1 * (outer_sign * pt.radius);
            if cos_half > 0.25 {
                let raw_len = pt.radius / cos_half;
                let max_len = (0.5 * seg_len[s0].min(seg_len[s1])).hypot(pt.radius);
                let inner_pt = pt.pos + m * (inner_sign * raw_len.min(max_len));
                if turn >= 0.0 {
                    end_l[s0] = inner_pt;
                    start_l[s1] = inner_pt;
                } else {
                    end_r[s0] = inner_pt;
                    start_r[s1] = inner_pt;
                }
                (inner_pt, o0, o1)
            } else {
                (pt.pos, o0, o1)
            }
        } else {
            (
                pt.pos,
                pt.pos + n0 * (outer_sign * pt.radius),
                pt.pos + n1 * (outer_sign * pt.radius),
            )
        };

        let uv_outer = if turn >= 0.0 { 1.0 } else { 0.0 };
        let uv_anchor = if anchor == pt.pos {
            0.5
        } else {
            1.0 - uv_outer
        };
        let va = out.push_vert(anchor, v, pt.color, [pt.u, uv_anchor]);

        let angle = dot_n.acos();
        if pt.miter_angle <= 1e-4 {
            // Round join (Blender default).
            let steps = ((angle / (PI / 8.0)).ceil() as usize).clamp(1, 16);
            let d0 = n0 * outer_sign;
            let d1 = n1 * outer_sign;
            let sin_a = angle.sin();
            let mut prev_v = out.push_vert(outer0, v, pt.color, [pt.u, uv_outer]);
            for k in 1..=steps {
                let frac = k as f32 / steps as f32;
                let dir = if k == steps {
                    d1
                } else if sin_a > 1e-4 {
                    (d0 * ((1.0 - frac) * angle).sin() + d1 * (frac * angle).sin()) / sin_a
                } else {
                    d0.lerp(d1, frac).normalize_or(d0)
                };
                let cur_p = pt.pos + dir * pt.radius;
                let cur_v = out.push_vert(cur_p, v, pt.color, [pt.u, uv_outer]);
                out.push_tri(va, prev_v, cur_v, v, shader_idx);
                prev_v = cur_v;
            }
        } else {
            // Miter or bevel join.
            let interior_angle = (-t0).dot(t1).clamp(-1.0, 1.0).acos();
            let use_miter = pt.miter_angle < PI - 1e-3
                && interior_angle >= pt.miter_angle
                && sum_n.length_squared() > 1e-6;
            let v0 = out.push_vert(outer0, v, pt.color, [pt.u, uv_outer]);
            let v1 = out.push_vert(outer1, v, pt.color, [pt.u, uv_outer]);
            if use_miter {
                let m = sum_n.normalize();
                let cos_half = m.dot(n0).abs();
                if cos_half > 0.1 {
                    let mp = pt.pos + m * (outer_sign * (pt.radius / cos_half));
                    let vm = out.push_vert(mp, v, pt.color, [pt.u, uv_outer]);
                    out.push_tri(va, v0, vm, v, shader_idx);
                    out.push_tri(va, vm, v1, v, shader_idx);
                } else {
                    out.push_tri(va, v0, v1, v, shader_idx);
                }
            } else {
                out.push_tri(va, v0, v1, v, shader_idx);
            }
        }
    }

    // Emit segment quads.
    for s in 0..seg_count {
        let a = &pts[s];
        let b = &pts[(s + 1) % n];
        if a.radius <= 1e-8 && b.radius <= 1e-8 {
            continue;
        }
        let va_n = cam.to_camera(a.pos);
        let vb_n = cam.to_camera(b.pos);
        let u_b = if cyclic && s + 1 == n {
            a.u + seg_len[s] * u_scale * mat_u_scale
        } else {
            b.u
        };
        let i0 = out.push_vert(start_l[s], va_n, a.color, [a.u, 0.0]);
        let i1 = out.push_vert(start_r[s], va_n, a.color, [a.u, 1.0]);
        let i2 = out.push_vert(end_r[s], vb_n, b.color, [u_b, 1.0]);
        let i3 = out.push_vert(end_l[s], vb_n, b.color, [u_b, 0.0]);
        let v = seg_v[s];
        out.push_tri(i0, i1, i2, v, shader_idx);
        out.push_tri(i0, i2, i3, v, shader_idx);
    }

    // End caps for open strokes.
    if !cyclic {
        if start_cap == GpCapType::Round && pts[0].radius > 1e-8 {
            emit_round_cap(&pts[0], -seg_t[0], seg_n[0], cam, shader_idx, out);
        }
        let last = n - 1;
        if end_cap == GpCapType::Round && pts[last].radius > 1e-8 {
            emit_round_cap(
                &pts[last],
                seg_t[seg_count - 1],
                seg_n[seg_count - 1],
                cam,
                shader_idx,
                out,
            );
        }
    }
}

fn emit_round_cap(
    pt: &StrokePt,
    out_dir: Vec3,
    side: Vec3,
    cam: CameraView,
    shader_idx: usize,
    out: &mut LayerMesh,
) {
    let v = cam.to_camera(pt.pos);
    // Project `out_dir` into the camera-facing plane orthogonal to `v` and `side`.
    let fwd = v.cross(side).normalize_or(out_dir);
    let fwd = if fwd.dot(out_dir) >= 0.0 { fwd } else { -fwd };
    let center = out.push_vert(pt.pos, v, pt.color, [pt.u, 0.5]);
    let mut prev = out.push_vert(pt.pos - side * pt.radius, v, pt.color, [pt.u, 0.0]);
    for k in 1..=CAP_SEGMENTS {
        let theta = PI * (k as f32 / CAP_SEGMENTS as f32);
        let (s, c) = theta.sin_cos();
        let dir = -side * c + fwd * s;
        let uv_v = 0.5 - 0.5 * c;
        let cur = out.push_vert(pt.pos + dir * pt.radius, v, pt.color, [pt.u, uv_v]);
        out.push_tri(center, prev, cur, v, shader_idx);
        prev = cur;
    }
}

fn emit_point_stamp(
    pt: &StrokePt,
    is_dot: bool,
    aspect: f32,
    angle: f32,
    cam: CameraView,
    shader_idx: usize,
    out: &mut LayerMesh,
) {
    let v = cam.to_camera(pt.pos);
    let base_r = cam.up.cross(v).normalize_or(cam.right);
    let base_u = v.cross(base_r).normalize_or(cam.up);
    let (s, c) = angle.sin_cos();
    let rx = (base_r * c + base_u * s) * pt.radius;
    let ry = (-base_r * s + base_u * c) * (pt.radius / aspect.max(0.01));
    if is_dot {
        let center = out.push_vert(pt.pos, v, pt.color, [0.5, 0.5]);
        let mut ring = Vec::with_capacity(DOT_SEGMENTS);
        for k in 0..DOT_SEGMENTS {
            let a = TAU * (k as f32 / DOT_SEGMENTS as f32);
            let (sa, ca) = a.sin_cos();
            ring.push(out.push_vert(
                pt.pos + rx * ca + ry * sa,
                v,
                pt.color,
                [0.5 + 0.5 * ca, 0.5 + 0.5 * sa],
            ));
        }
        for k in 0..DOT_SEGMENTS {
            out.push_tri(center, ring[k], ring[(k + 1) % DOT_SEGMENTS], v, shader_idx);
        }
    } else {
        let i0 = out.push_vert(pt.pos - rx - ry, v, pt.color, [0.0, 0.0]);
        let i1 = out.push_vert(pt.pos + rx - ry, v, pt.color, [1.0, 0.0]);
        let i2 = out.push_vert(pt.pos + rx + ry, v, pt.color, [1.0, 1.0]);
        let i3 = out.push_vert(pt.pos - rx + ry, v, pt.color, [0.0, 1.0]);
        out.push_tri(i0, i1, i2, v, shader_idx);
        out.push_tri(i0, i2, i3, v, shader_idx);
    }
}

fn curve_plane_normal(pts: &[[f32; 3]]) -> Vec3 {
    if pts.len() >= 3 {
        let o = Vec3::from(pts[0]);
        let mut n = Vec3::ZERO;
        for i in 1..pts.len() - 1 {
            n += (Vec3::from(pts[i]) - o).cross(Vec3::from(pts[i + 1]) - o);
        }
        if n.length_squared() > 1e-12 {
            return n.normalize();
        }
    }
    if pts.len() >= 2 {
        let t = (Vec3::from(pts[pts.len() - 1]) - Vec3::from(pts[0])).normalize_or(Vec3::X);
        if t.y.abs() < 0.9 {
            return Vec3::NEG_Y;
        }
        return Vec3::Z;
    }
    Vec3::NEG_Y
}

// --- Deterministic Blender-style hashes ---

fn bli_hash_string(s: &str) -> u32 {
    let mut h: u32 = 5381;
    for &b in s.as_bytes() {
        h = h.wrapping_mul(33).wrapping_add(u32::from(b));
    }
    h
}

fn bli_hash_int_01(mut k: u32) -> f32 {
    k = !k.wrapping_add(k << 15);
    k ^= k >> 12;
    k = k.wrapping_add(k << 2);
    k ^= k >> 4;
    k = k.wrapping_mul(2057);
    k ^= k >> 16;
    (k as f64 / 4_294_967_296.0) as f32
}

fn halton(mut index: u32, base: u32) -> f64 {
    let mut f = 1.0f64;
    let mut r = 0.0f64;
    let b = f64::from(base);
    while index > 0 {
        f /= b;
        r += f * f64::from(index % base);
        index /= base;
    }
    r
}

fn halton_3d(index: u32) -> [f64; 3] {
    [halton(index, 2), halton(index, 3), halton(index, 7)]
}

// --- Cycles shader graph construction ---

fn build_gp_shader(
    blend: &Blend<'_>,
    dir: &Path,
    scene: &mut Scene,
    spec: &GpShaderSpec,
    warnings: &mut Vec<String>,
) -> Result<MaterialGraph> {
    let mut nodes = BTreeMap::new();
    let mut links = Vec::new();
    let mut next_id = 1u32;
    let mut add_node = |ty: &'static str, params: Vec<(&'static str, Value)>| -> u32 {
        let id = next_id;
        next_id += 1;
        nodes.insert(
            id,
            Node {
                ty,
                params: params.into_iter().collect(),
            },
        );
        id
    };

    let attr = add_node(
        "attribute",
        vec![("attribute", Value::Str(GP_COLOR_ATTR.to_string()))],
    );
    let mut col_src = (attr, "color");
    let mut alpha_src = (attr, "alpha");

    match &spec.kind {
        GpShaderKind::Solid => {}
        GpShaderKind::Textured {
            image_old,
            mix_tex_bits,
            clamp,
        } => match image::texture(blend, dir, *image_old, &mut scene.assets) {
            Ok(hash) => {
                let img_val = blend.get(*image_old);
                let space_raw = img_val.map_or("", |v| v.string("colorspace_settings.name"));
                let space = match space_raw {
                    "" => "sRGB",
                    "Non-Color" | "Non-Colour" | "Non-Color Data" => "Non-Color",
                    "Linear" => "Linear Rec.709",
                    other => other,
                };
                let alpha_type = match img_val.map(|v| v.int("alpha_mode")) {
                    Some(0) => "straight",
                    Some(1) => "premul",
                    _ => "auto",
                };
                let tc = add_node("texture_coordinate", vec![]);
                let tex = add_node(
                    "image_texture",
                    vec![
                        ("filename", Value::Asset(hash)),
                        ("colorspace", Value::Str(space.to_string())),
                        ("alpha_type", Value::Enum(alpha_type.to_string())),
                        (
                            "extension",
                            Value::Enum(if *clamp { "clamp" } else { "periodic" }.to_string()),
                        ),
                    ],
                );
                links.push(Link {
                    src: tc,
                    out: "UV",
                    dst: tex,
                    inlet: "vector",
                });
                let mix_tex = f32::from_bits(*mix_tex_bits).clamp(0.0, 1.0);
                let mix_c = add_node(
                    "mix_color",
                    vec![
                        ("blend_type", Value::Enum("mix".to_string())),
                        ("fac", Value::F32(mix_tex)),
                        ("use_clamp", Value::Bool(true)),
                    ],
                );
                links.push(Link {
                    src: col_src.0,
                    out: col_src.1,
                    dst: mix_c,
                    inlet: "a",
                });
                links.push(Link {
                    src: tex,
                    out: "color",
                    dst: mix_c,
                    inlet: "b",
                });
                let mul_a = add_node(
                    "math",
                    vec![
                        ("math_type", Value::Enum("multiply".to_string())),
                        ("use_clamp", Value::Bool(true)),
                    ],
                );
                links.push(Link {
                    src: alpha_src.0,
                    out: alpha_src.1,
                    dst: mul_a,
                    inlet: "value1",
                });
                links.push(Link {
                    src: tex,
                    out: "alpha",
                    dst: mul_a,
                    inlet: "value2",
                });
                col_src = (mix_c, "result");
                alpha_src = (mul_a, "value");
            }
            Err(err) => {
                warnings.push(format!(
                    "Grease Pencil texture image {image_old} failed to load: {err}"
                ));
            }
        },
        GpShaderKind::Gradient { radial, ramp: band } => {
            let tc = add_node("texture_coordinate", vec![]);
            let fac_src = if *radial {
                let ma = add_node(
                    "vector_math",
                    vec![
                        ("math_type", Value::Enum("multiply_add".to_string())),
                        ("vector2", Value::F3([2.0, 2.0, 0.0])),
                        ("vector3", Value::F3([-1.0, -1.0, 0.0])),
                    ],
                );
                links.push(Link {
                    src: tc,
                    out: "UV",
                    dst: ma,
                    inlet: "vector1",
                });
                let len = add_node(
                    "vector_math",
                    vec![("math_type", Value::Enum("length".to_string()))],
                );
                links.push(Link {
                    src: ma,
                    out: "vector",
                    dst: len,
                    inlet: "vector1",
                });
                let cl = add_node(
                    "math",
                    vec![
                        ("math_type", Value::Enum("minimum".to_string())),
                        ("value2", Value::F32(1.0)),
                        ("use_clamp", Value::Bool(true)),
                    ],
                );
                links.push(Link {
                    src: len,
                    out: "value",
                    dst: cl,
                    inlet: "value1",
                });
                (cl, "value")
            } else {
                let grad = add_node(
                    "gradient_texture",
                    vec![("gradient_type", Value::Enum("linear".to_string()))],
                );
                links.push(Link {
                    src: tc,
                    out: "UV",
                    dst: grad,
                    inlet: "vector",
                });
                (grad, "fac")
            };
            let ramp_val = ramp::ramp(scene, band)?;
            let rr = add_node(
                "rgb_ramp",
                vec![
                    ("color_ramp", ramp_val),
                    ("interpolate", Value::Bool(ramp::interpolate(band))),
                ],
            );
            links.push(Link {
                src: fac_src.0,
                out: fac_src.1,
                dst: rr,
                inlet: "fac",
            });
            let mul_a = add_node(
                "math",
                vec![
                    ("math_type", Value::Enum("multiply".to_string())),
                    ("use_clamp", Value::Bool(true)),
                ],
            );
            links.push(Link {
                src: alpha_src.0,
                out: alpha_src.1,
                dst: mul_a,
                inlet: "value1",
            });
            links.push(Link {
                src: rr,
                out: "alpha",
                dst: mul_a,
                inlet: "value2",
            });
            col_src = (rr, "color");
            alpha_src = (mul_a, "value");
        }
    }

    match spec.blend_mode {
        GpBlendMode::Add if !spec.use_lights => {
            let em = add_node("emission", vec![]);
            links.push(Link {
                src: col_src.0,
                out: col_src.1,
                dst: em,
                inlet: "color",
            });
            links.push(Link {
                src: alpha_src.0,
                out: alpha_src.1,
                dst: em,
                inlet: "strength",
            });
            let tr = add_node("transparent_bsdf", vec![("color", Value::F3([1.0; 3]))]);
            let add = add_node("add_closure", vec![]);
            links.push(Link {
                src: tr,
                out: "BSDF",
                dst: add,
                inlet: "closure1",
            });
            links.push(Link {
                src: em,
                out: "emission",
                dst: add,
                inlet: "closure2",
            });
            links.push(Link {
                src: add,
                out: "closure",
                dst: 0,
                inlet: "surface",
            });
        }
        GpBlendMode::Multiply if !spec.use_lights => {
            let mix_c = add_node(
                "mix_color",
                vec![
                    ("blend_type", Value::Enum("mix".to_string())),
                    ("a", Value::F3([1.0; 3])),
                    ("use_clamp", Value::Bool(true)),
                ],
            );
            links.push(Link {
                src: col_src.0,
                out: col_src.1,
                dst: mix_c,
                inlet: "b",
            });
            links.push(Link {
                src: alpha_src.0,
                out: alpha_src.1,
                dst: mix_c,
                inlet: "fac",
            });
            let tr = add_node("transparent_bsdf", vec![]);
            links.push(Link {
                src: mix_c,
                out: "result",
                dst: tr,
                inlet: "color",
            });
            links.push(Link {
                src: tr,
                out: "BSDF",
                dst: 0,
                inlet: "surface",
            });
        }
        _ => {
            let (surf_id, surf_out) = if spec.use_lights {
                let diff = add_node("diffuse_bsdf", vec![("roughness", Value::F32(0.0))]);
                links.push(Link {
                    src: col_src.0,
                    out: col_src.1,
                    dst: diff,
                    inlet: "color",
                });
                (diff, "BSDF")
            } else {
                let em = add_node("emission", vec![("strength", Value::F32(1.0))]);
                links.push(Link {
                    src: col_src.0,
                    out: col_src.1,
                    dst: em,
                    inlet: "color",
                });
                (em, "emission")
            };
            if spec.opaque {
                links.push(Link {
                    src: surf_id,
                    out: surf_out,
                    dst: 0,
                    inlet: "surface",
                });
            } else {
                let tr = add_node("transparent_bsdf", vec![("color", Value::F3([1.0; 3]))]);
                let mix = add_node("mix_closure", vec![]);
                links.push(Link {
                    src: tr,
                    out: "BSDF",
                    dst: mix,
                    inlet: "closure1",
                });
                links.push(Link {
                    src: surf_id,
                    out: surf_out,
                    dst: mix,
                    inlet: "closure2",
                });
                links.push(Link {
                    src: alpha_src.0,
                    out: alpha_src.1,
                    dst: mix,
                    inlet: "fac",
                });
                links.push(Link {
                    src: mix,
                    out: "closure",
                    dst: 0,
                    inlet: "surface",
                });
            }
        }
    }

    Ok(MaterialGraph { nodes, links })
}
