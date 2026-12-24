//! Saved-frame simulation and mesh cache application to authored positions.
//!
//! Only fixed-topology baked positions are supported. A missing sample
//! causes the complete stack to fall back to its authored cage.

use ba_blend::{
    Blend, Value,
    mesh::{
        GenericAttribute, Mesh,
        cache::{self, MeshCacheFormat, PointCacheKind},
        usd,
    },
    scene::Object,
};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

const PTCACHE_EXTERNAL: i64 = 1 << 9;

/// Full per-frame evaluated mesh from a topology-changing cache (e.g. USD
/// `MESH_SEQUENCE_CACHE`), together with any non-color generic primvars.
#[derive(Clone, Debug)]
pub(in crate::blend_bridge) struct StagedCache {
    pub mesh: Mesh,
    pub generic_attributes: Vec<GenericAttribute>,
}

pub(super) fn is_cache_modifier(kind: &str) -> bool {
    matches!(
        kind,
        "CLOTH" | "SOFT_BODY" | "MESH_CACHE" | "MESH_SEQUENCE_CACHE"
    )
}

/// Saved scene FPS (frs_sec / frs_sec_base), fallback 24.
fn saved_fps(file: &Blend<'_>) -> f64 {
    let Some(scene) = scene(file) else {
        return 24.0;
    };
    let Some(r) = scene.field("r") else {
        return 24.0;
    };
    let sec = r.int("frs_sec");
    let base = f64::from(r.float("frs_sec_base"));
    if sec > 0 && base.is_finite() && base > 0.0 {
        sec as f64 / base
    } else {
        24.0
    }
}

fn scene<'a>(file: &'a Blend<'_>) -> Option<Value<'a>> {
    file.ids("GLOB")
        .next()
        .and_then(|v| v.follow("curscene"))
        .filter(|v| v.ty() == "Scene")
        .or_else(|| file.ids("SC").next())
}

fn c_string(v: Value<'_>, name: &str) -> String {
    let Some(field) = v.field(name) else {
        return String::new();
    };
    let bytes = field.bytes();
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

fn resolve_path(raw: &str, dir: &Path) -> Option<PathBuf> {
    let relative = Path::new(raw.strip_prefix("//").unwrap_or(raw));
    if raw.is_empty()
        || relative.components().any(|c| {
            !matches!(
                c,
                std::path::Component::Normal(_) | std::path::Component::CurDir
            )
        })
    {
        return None;
    }
    let root = dir.canonicalize().ok()?;
    let resolved = root.join(relative).canonicalize().ok()?;
    resolved.starts_with(root).then_some(resolved)
}

fn hex_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len() * 2);
    for byte in name.bytes() {
        use std::fmt::Write;
        let _ = write!(&mut out, "{byte:02X}");
    }
    out
}

/// Resolve a `CacheFile.filepath` against the document directory (for `//...`
/// Blender-relative paths) or as an absolute path on disk.
fn resolve_cache_file_path(raw: &str, dir: &Path) -> Option<PathBuf> {
    if raw.is_empty() {
        return None;
    }
    if let Some(rel) = raw.strip_prefix("//") {
        let candidate = dir.join(rel);
        return candidate.is_file().then_some(candidate);
    }
    let path = Path::new(raw);
    if path.is_absolute() {
        return path.is_file().then(|| path.to_path_buf());
    }
    let candidate = dir.join(path);
    candidate.is_file().then_some(candidate)
}

/// Substitute an integer frame number into a file-sequence path such as
/// `sim_####.usd` or `sim_0001.usd`.
fn substitute_sequence_frame(raw: &str, frame: i32) -> String {
    let Some(slash) = raw.rfind(['/', '\\']).map(|i| i + 1).or(Some(0)) else {
        return raw.to_owned();
    };
    let (prefix, filename) = raw.split_at(slash);
    let (stem, ext) = match filename.rsplit_once('.') {
        Some((s, e)) => (s, format!(".{e}")),
        None => (filename, String::new()),
    };
    if let Some(hash_end) = stem.rfind('#') {
        let hash_start = stem[..=hash_end]
            .rfind(|c| c != '#')
            .map_or(0, |i| i + 1);
        let width = hash_end - hash_start + 1;
        return format!(
            "{prefix}{}{frame:0width$}{}{ext}",
            &stem[..hash_start],
            &stem[hash_end + 1..]
        );
    }
    if let Some(digit_end) = stem.rfind(|c: char| c.is_ascii_digit()) {
        let digit_start = stem[..=digit_end]
            .rfind(|c: char| !c.is_ascii_digit())
            .map_or(0, |i| i + 1);
        let width = digit_end - digit_start + 1;
        return format!(
            "{prefix}{}{frame:0width$}{}{ext}",
            &stem[..digit_start],
            &stem[digit_end + 1..]
        );
    }
    raw.to_owned()
}

/// Stage leading cache deformations alongside saved-frame armature
/// samples. The document directory is available here, before mesh users
/// share cages. Never resolve paths relative to the process working directory.
pub(in crate::blend_bridge) fn stage(
    file: &Blend<'_>,
    dir: &Path,
    objects: &[Object],
    frame: f32,
    positions: &mut HashMap<u64, Vec<[f32; 3]>>,
    cache_meshes: &mut HashMap<u64, StagedCache>,
    warnings: &mut Vec<String>,
) {
    if !objects.iter().any(|o| {
        o.modifiers
            .iter()
            .any(|m| m.show_render && is_cache_modifier(&m.kind))
    }) {
        return;
    }
    let members = scene(file).and_then(crate::blend_bridge::members);
    let fps = saved_fps(file);
    let frame = f64::from(frame);
    for object in objects {
        if members
            .as_ref()
            .is_some_and(|set| !set.contains(&object.old))
        {
            continue;
        }
        let Some(m) = object
            .modifiers
            .iter()
            .find(|m| m.show_render && m.kind != "COLLISION")
        else {
            continue;
        };
        if !is_cache_modifier(&m.kind) {
            continue;
        }
        let Some(raw) = file.get(object.data).filter(|x| x.ty() == "Mesh") else {
            continue;
        };
        let Some(value) = file.get(m.old) else {
            continue;
        };
        if m.kind == "MESH_SEQUENCE_CACHE" {
            match stage_sequence_cache(object, &m.name, value, file, dir, frame, fps) {
                SeqCacheOutcome::FullMesh(staged) => {
                    cache_meshes.insert(object.old, *staged);
                }
                SeqCacheOutcome::Positions(pts) => {
                    if pts.iter().flatten().all(|c| c.is_finite()) {
                        positions.insert(object.old, pts);
                    }
                }
                SeqCacheOutcome::Warn(msg) => {
                    warnings.push(msg);
                }
                SeqCacheOutcome::Disabled => {}
            }
            continue;
        }
        let cost = raw
            .int("verts_num")
            .max(raw.int("totvert"))
            .max(raw.int("corners_num"))
            .max(raw.int("totloop"));
        if cost <= 0 {
            continue;
        }
        let Ok(mesh) = file.mesh(object.data) else {
            continue;
        };
        let sample = match m.kind.as_str() {
            "CLOTH" | "SOFT_BODY" => point_cache_positions(
                file, object, &m.kind, value, &mesh, dir, frame,
            )
            .and_then(|mut points| {
                // Soft-body and cloth caches store simulated world positions.
                let inverse = glam::Mat4::from_cols_array_2d(&object.matrix_world).inverse();
                if !inverse.is_finite() {
                    return None;
                }
                for p in &mut points {
                    *p = inverse.transform_point3((*p).into()).to_array();
                }
                Some(points)
            }),
            "MESH_CACHE" => mesh_cache_positions(value, &mesh, dir, frame, fps),
            _ => None,
        };
        if let Some(sample) = sample
            && sample.len() == mesh.positions.len()
            && sample.iter().flatten().all(|c| c.is_finite())
        {
            positions.insert(object.old, sample);
        } else if m.kind == "MESH_CACHE" {
            let raw_path = c_string(value, "filepath");
            warnings.push(format!(
                "Object '{}': MESH_CACHE '{}' could not load cache file '{}' — geometry will hold authored mesh",
                object.name, m.name, raw_path
            ));
        }
    }
}

fn point_cache_value<'a>(
    file: &'a Blend<'_>,
    object: &Object,
    kind: &str,
    value: Value<'a>,
) -> Option<Value<'a>> {
    match kind {
        "CLOTH" => value
            .follow("point_cache")
            .or_else(|| value.list("ptcaches").next()),
        "SOFT_BODY" => {
            let object_value = file.get(object.old)?;
            let soft = object_value.follow("soft")?;
            let shared = soft.follow("shared");
            if let Some(shared) = shared
                && let Some(cache) = shared
                    .follow("pointcache")
                    .or_else(|| shared.list("ptcaches").next())
            {
                return Some(cache);
            }
            soft.follow("pointcache")
                .or_else(|| soft.list("ptcaches").next())
        }
        _ => None,
    }
}

pub(super) fn candidate_point_cache_paths(
    cache_value: Value<'_>,
    object: &Object,
    dir: &Path,
    frame: i32,
) -> Vec<PathBuf> {
    let flag = cache_value.int("flag");
    let index = cache_value.int("index");
    let name = c_string(cache_value, "name");
    let base = if name.is_empty() {
        hex_name(&object.name)
    } else {
        name
    };
    let external = flag & PTCACHE_EXTERNAL != 0;
    if base.contains(['/', '\\']) {
        return Vec::new();
    }
    let relative = if external {
        c_string(cache_value, "path")
    } else {
        // Only use the stored document basename. Do not scan siblings
        // or resolve Blender's original absolute directory.
        let Some(glob) = cache_value.file().ids("GLOB").next() else {
            return Vec::new();
        };
        let name = glob.string("filepath");
        let name = if name.is_empty() {
            glob.string("filename")
        } else {
            name
        };
        let Some(stem) = name
            .rsplit(['/', '\\'])
            .next()
            .and_then(|s| s.strip_suffix(".blend"))
            .filter(|s| !s.is_empty())
        else {
            return Vec::new();
        };
        format!("blendcache_{stem}")
    };
    let Some(folder) = resolve_path(&relative, dir) else {
        return Vec::new();
    };
    let mut suffixes = Vec::new();
    if external && index < 0 {
        suffixes.push(format!("{base}_{frame:06}.bphys"));
    } else if index >= 0 {
        suffixes.push(format!("{base}_{frame:06}_{index:02}.bphys"));
    } else {
        suffixes.push(format!("{base}_{frame:06}_00.bphys"));
        suffixes.push(format!("{base}_{frame:06}.bphys"));
    }
    suffixes
        .into_iter()
        .filter_map(|name| resolve_path(&name, &folder))
        .collect()
}

// BKE_ptcache_blend_write serializes one independently owned float
// array per field. Dense cloth/soft-body caches use channel 1 (location);
// sparse particle caches need an index buffer and are not interchangeable.
fn embedded_positions(cache: Value<'_>, frame: i32) -> Option<Vec<[f32; 3]>> {
    let entry = cache
        .list("mem_cache")
        .find(|p| p.ty() == "PTCacheMem" && p.int("frame") == i64::from(frame))?;
    let count = usize::try_from(entry.int("totpoint")).ok()?;
    if count == 0 || entry.int("data_types") & 3 != 2 {
        return None;
    }
    let bytes = entry.field("data")?.at(1)?.data("")?;
    if bytes.len() != count.checked_mul(12)? {
        return None;
    }
    let endian = entry.header().endian;
    let mut points = Vec::with_capacity(count);
    for p in bytes.as_chunks::<12>().0 {
        let [x, y, z] = *p.as_chunks::<4>().0.first_chunk::<3>()?;
        let point = [x, y, z].map(|v| endian.f32(v));
        if !point.iter().all(|c| c.is_finite()) {
            return None;
        }
        points.push(point);
    }
    Some(points)
}

fn read_point_cache_frame(
    cache_value: Value<'_>,
    kind: &str,
    object: &Object,
    dir: &Path,
    frame: i32,
) -> Option<Vec<[f32; 3]>> {
    if cache_value.int("flag") & ((1 << 6) | PTCACHE_EXTERNAL) == 0 {
        return embedded_positions(cache_value, frame);
    }
    let cache_kind = match kind {
        "CLOTH" => PointCacheKind::Cloth,
        "SOFT_BODY" => PointCacheKind::SoftBody,
        _ => return None,
    };
    for path in candidate_point_cache_paths(cache_value, object, dir, frame) {
        let Some(data) = cache::read_file_bounded(&path) else {
            continue;
        };
        if let Some(positions) = cache::parse_bphys(&data, cache_kind) {
            return Some(positions);
        }
    }
    None
}

fn point_cache_positions(
    file: &Blend<'_>,
    object: &Object,
    kind: &str,
    value: Value<'_>,
    mesh: &Mesh,
    dir: &Path,
    frame: f64,
) -> Option<Vec<[f32; 3]>> {
    if !frame.is_finite() {
        return None;
    }
    let cache_value = point_cache_value(file, object, kind, value)?;
    let verts = mesh.positions.len();
    let start = cache_value.int("startframe");
    let end = cache_value.int("endframe");
    let step = cache_value.int("step").max(1);
    if start > end {
        return None;
    }
    let frame = frame.clamp(start as f64, end as f64);
    let floor = start + ((frame.floor() as i64 - start) / step) * step;
    let ceil = (floor + step).min(end);
    let frac = if ceil == floor {
        0.
    } else {
        (frame - floor as f64) / (ceil - floor) as f64
    };
    let (floor, ceil) = (i32::try_from(floor).ok()?, i32::try_from(ceil).ok()?);
    let at = |number: i32| -> Option<Vec<[f32; 3]>> {
        let positions = read_point_cache_frame(cache_value, kind, object, dir, number)?;
        (positions.len() == verts).then_some(positions)
    };
    if frac > 1e-4 && frac < 1.0 - 1e-4 {
        match (at(floor), at(ceil)) {
            (Some(a), Some(b)) if a.len() == b.len() => {
                let w = frac as f32;
                let inv = 1.0 - w;
                Some(
                    a.into_iter()
                        .zip(b)
                        .map(|(p, q)| {
                            [
                                p[0] * inv + q[0] * w,
                                p[1] * inv + q[1] * w,
                                p[2] * inv + q[2] * w,
                            ]
                        })
                        .collect(),
                )
            }
            (Some(a), _) => Some(a),
            (_, Some(b)) => Some(b),
            _ => None,
        }
    } else {
        at(if frac < 0.5 { floor } else { ceil })
    }
}

fn mesh_cache_positions(
    value: Value<'_>,
    mesh: &Mesh,
    dir: &Path,
    frame: f64,
    fps: f64,
) -> Option<Vec<[f32; 3]>> {
    if value.ty() != "MeshCacheModifierData" {
        return None;
    }
    let factor = value.float("factor");
    if !factor.is_finite() || factor <= 0.0 {
        return None;
    }
    let raw_path = c_string(value, "filepath");
    let path = resolve_path(&raw_path, dir)?;
    let format = match value.int("type") {
        1 => MeshCacheFormat::Mdd,
        2 => MeshCacheFormat::Pc2,
        _ => return None,
    };
    // Relative deformation integration depends on the authored shape-key mesh
    // and is not a position overwrite; leave it as pass-through.
    if value.int("deform_mode") == 1 {
        return None;
    }
    let time_mode = value.int("time_mode") as i32;
    let play_mode = value.int("play_mode") as i32;
    let time = if play_mode == 0 {
        let base = match time_mode {
            0 => frame,
            1 => frame / fps,
            _ => frame / fps,
        };
        (f64::from(value.float("frame_scale")) * base - f64::from(value.float("frame_start")))
            as f32
    } else {
        match time_mode {
            0 => value.float("eval_frame"),
            1 => value.float("eval_time"),
            _ => value.float("eval_factor"),
        }
    };
    let data = cache::read_file_bounded(&path)?;
    let mut positions = cache::mesh_cache_type_positions(
        &data,
        format,
        mesh.positions.len(),
        value.int("interp") as i32,
        time,
        fps as f32,
        time_mode,
    )?;

    let forward = value.int("forward_axis");
    let up = value.int("up_axis");
    let flip = value.int("flip_axis") as u32;
    let matrix = if forward == 1 && up == 2 {
        None
    } else {
        cache::axis_conversion(forward, up)
    };
    if let Some(m) = matrix {
        for p in &mut positions {
            let x = p[0];
            let y = p[1];
            let z = p[2];
            *p = [
                m[0][0] * x + m[0][1] * y + m[0][2] * z,
                m[1][0] * x + m[1][1] * y + m[1][2] * z,
                m[2][0] * x + m[2][1] * y + m[2][2] * z,
            ];
        }
    }
    if flip != 0 {
        for p in &mut positions {
            if flip & 1 != 0 {
                p[0] = -p[0];
            }
            if flip & 2 != 0 {
                p[1] = -p[1];
            }
            if flip & 4 != 0 {
                p[2] = -p[2];
            }
        }
    }

    let original = &mesh.positions;
    let invert = value.int("flag") & 1 != 0;
    let defgrp = c_string(value, "defgrp_name");
    let group = if defgrp.is_empty() {
        None
    } else {
        mesh.vertex_groups.iter().position(|name| *name == defgrp)
    };
    if let Some(group) = group {
        let global_factor = if invert { -factor } else { factor };
        let global_offset = if invert { factor } else { 0.0 };
        for (i, target) in positions.iter_mut().enumerate() {
            let weight = mesh
                .weights
                .get(i)
                .and_then(|list| {
                    list.iter()
                        .find(|(g, _)| *g == group as u32)
                        .map(|(_, w)| *w)
                })
                .unwrap_or(0.0);
            let local = global_offset + weight * global_factor;
            let source = original[i];
            for k in 0..3 {
                target[k] = source[k] + (target[k] - source[k]) * local;
            }
        }
    } else if factor < 1.0 {
        for (source, target) in original.iter().zip(positions.iter_mut()) {
            for k in 0..3 {
                target[k] = source[k] + (target[k] - source[k]) * factor;
            }
        }
    }
    Some(positions)
}

enum SeqCacheOutcome {
    FullMesh(Box<StagedCache>),
    Positions(Vec<[f32; 3]>),
    Warn(String),
    Disabled,
}

fn is_usd_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| {
            ext.eq_ignore_ascii_case("usd")
                || ext.eq_ignore_ascii_case("usda")
                || ext.eq_ignore_ascii_case("usdc")
        })
}

fn stage_sequence_cache(
    object: &Object,
    mod_name: &str,
    value: Value<'_>,
    file: &Blend<'_>,
    dir: &Path,
    frame: f64,
    fps: f64,
) -> SeqCacheOutcome {
    if value.ty() != "MeshSeqCacheModifierData" {
        return SeqCacheOutcome::Disabled;
    }
    let read_flag = value.int("read_flag");
    // read_flag bit 0 (MOD_MESHSEQ_READ_VERT) = 1. When read_flag == 0, default to reading verts
    // only if explicitly set; Blender initializes read_flag with VERT|POLY|UV|COLOR.
    if read_flag & 1 == 0 {
        return SeqCacheOutcome::Disabled;
    }
    let Some(cache_file) = value.follow("cache_file") else {
        return SeqCacheOutcome::Warn(format!(
            "Object '{}': MESH_SEQUENCE_CACHE '{}' has no CacheFile assigned — geometry will hold authored mesh",
            object.name, mod_name
        ));
    };
    let raw_filepath = c_string(cache_file, "filepath");
    if raw_filepath.is_empty() {
        return SeqCacheOutcome::Warn(format!(
            "Object '{}': MESH_SEQUENCE_CACHE '{}' has an empty CacheFile filepath — geometry will hold authored mesh",
            object.name, mod_name
        ));
    }
    let sequence = cache_file.int("is_sequence") != 0;
    let cache_frame = if cache_file.int("override_frame") != 0 {
        f64::from(cache_file.float("frame"))
    } else {
        frame - f64::from(cache_file.float("frame_offset"))
    };
    let effective_filepath = if sequence {
        substitute_sequence_frame(&raw_filepath, cache_frame.round() as i32)
    } else {
        raw_filepath.clone()
    };
    let Some(path) = resolve_cache_file_path(&effective_filepath, dir)
        .or_else(|| resolve_cache_file_path(&raw_filepath, dir))
    else {
        return SeqCacheOutcome::Warn(format!(
            "Object '{}': MESH_SEQUENCE_CACHE '{}' references missing cache file '{}' — geometry will hold authored mesh",
            object.name, mod_name, effective_filepath
        ));
    };

    let cf_type = cache_file.int("type");
    let object_path = c_string(value, "object_path");
    let interpolate = read_flag & (1 << 4) != 0;

    // USD cache (CACHEFILE_TYPE_USD == 2, or inferred from .usd/.usda/.usdc extension).
    if cf_type == 2 || (cf_type == 0 && is_usd_extension(&path)) {
        let Some(data) = cache::read_file_bounded(&path) else {
            return SeqCacheOutcome::Warn(format!(
                "Object '{}': MESH_SEQUENCE_CACHE '{}' could not read USD cache '{}' — geometry will hold authored mesh",
                object.name,
                mod_name,
                path.display()
            ));
        };
        let scale = cache_file.float("scale");
        return match usd::read_usd_mesh(&data, &object_path, cache_frame, interpolate, scale) {
            Ok(usd_frame) => SeqCacheOutcome::FullMesh(Box::new(StagedCache {
                mesh: usd_frame.mesh,
                generic_attributes: usd_frame.generic_attributes,
            })),
            Err(err) => SeqCacheOutcome::Warn(format!(
                "Object '{}': MESH_SEQUENCE_CACHE '{}' failed to evaluate USD '{}': {err} — geometry will hold authored mesh",
                object.name,
                mod_name,
                path.display()
            )),
        };
    }

    // Alembic cache (CACHEFILE_TYPE_ALEMBIC == 1, or inferred from .abc extension).
    if cf_type == 1
        || (cf_type == 0
            && path
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("abc")))
    {
        if object_path.is_empty() {
            return SeqCacheOutcome::Warn(format!(
                "Object '{}': MESH_SEQUENCE_CACHE '{}' (Alembic '{}') has empty object_path — geometry will hold authored mesh",
                object.name,
                mod_name,
                path.display()
            ));
        }
        let time = if sequence {
            cache_frame
        } else if fps > 0.0 {
            cache_frame / fps
        } else {
            return SeqCacheOutcome::Warn(format!(
                "Object '{}': MESH_SEQUENCE_CACHE '{}' has invalid scene FPS",
                object.name, mod_name
            ));
        };
        let Ok(mesh) = file.mesh(object.data) else {
            return SeqCacheOutcome::Warn(format!(
                "Object '{}': MESH_SEQUENCE_CACHE '{}' (Alembic '{}') cannot evaluate without a base mesh",
                object.name,
                mod_name,
                path.display()
            ));
        };
        if let Some(data) = cache::read_file_bounded(&path)
            && let Some(positions) = cache::alembic_positions(&data, &object_path, time, interpolate)
            && positions.len() == mesh.positions.len()
        {
            return SeqCacheOutcome::Positions(positions);
        }
        return SeqCacheOutcome::Warn(format!(
            "Object '{}': MESH_SEQUENCE_CACHE '{}' (Alembic '{}') is unsupported or topology-changing (only fixed-topology Alembic Ogawa and native USD .usd/.usda/.usdc caches are supported) — geometry will hold authored mesh",
            object.name,
            mod_name,
            path.display()
        ));
    }

    SeqCacheOutcome::Warn(format!(
        "Object '{}': MESH_SEQUENCE_CACHE '{}' uses unsupported cache format '{}' — geometry will hold authored mesh",
        object.name,
        mod_name,
        path.display()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_cloth_uses_owner_space_and_saved_frame() {
        let file = Blend::parse(include_bytes!("../../../ba-blend/tests/cloth.blend")).unwrap();
        let objects: Vec<_> = file.objects().collect();
        let owner = objects.iter().find(|o| o.name == "Falling cloth").unwrap();
        let mut samples = HashMap::new();
        let mut cache_meshes = HashMap::new();
        let mut warnings = Vec::new();
        for (frame, z) in [(1., 0.), (4., -0.04536128), (2., -0.0057955)] {
            stage(&file, Path::new("."), &objects, frame, &mut samples, &mut cache_meshes, &mut warnings);
            let points = &samples[&owner.old];
            assert_eq!(points.len(), 25);
            assert!((points[0][2] - z).abs() < 1e-6);
        }
    }

    #[test]
    fn recognizes_only_cache_modifiers() {
        for kind in ["CLOTH", "SOFT_BODY", "MESH_CACHE", "MESH_SEQUENCE_CACHE"] {
            assert!(is_cache_modifier(kind));
        }
        for kind in ["SUBSURF", "MIRROR", "PARTICLE_SYSTEM", "COLLISION"] {
            assert!(!is_cache_modifier(kind));
        }
    }

    #[test]
    fn point_cache_filenames_follow_blend_encoding() {
        assert_eq!(hex_name("Flag.001"), "466C61672E303031");
        let base = hex_name("Cube");
        assert_eq!(base, "43756265");
    }

    #[test]
    fn relative_paths_resolve_against_blend_directory() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        std::fs::write(dir.join("a.pc2"), b"fixture").unwrap();
        assert_eq!(
            resolve_path("//a.pc2", dir),
            Some(dir.canonicalize().unwrap().join("a.pc2"))
        );
        assert!(resolve_path("/abs/a.mdd", dir).is_none());
        assert!(resolve_path("//../a.pc2", dir).is_none());
        assert!(resolve_path("", dir).is_none());
    }
}
