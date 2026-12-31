//! Modifier evaluation for native authoring meshes. Geometry stays in the
//! owning object's local basis; transforms are only folded into operands.
use crate::{Document, Geometry, Object, Transform, boolean, fallback};
use anyhow::{Context, Result, anyhow, bail, ensure};
use ba_geonodes_gpu::{
    Array, Bevel, BevelMode, Direction, Displace, Engine, Mesh, Mirror, Modifier, Solidify,
    Subsurf, Texture, Topology, evaluate_stack,
};
use glam::{Mat4, Vec3};
use serde_json::Value;
use std::collections::HashMap;

const MAX_ELEMENTS: usize = u32::MAX as usize;
const MAX_COORD: f64 = 1.0e30;

const COMMON_KEYS: &[&str] = &[
    "type",
    "name",
    "rna_type",
    "show_viewport",
    "show_render",
    "show_in_editmode",
    "show_on_cage",
    "show_expanded",
    "is_active",
    "use_apply_on_spline",
    "execution_time",
    "persistent_uid",
    "node_group",
    "use_pin_to_last",
    "is_override_data",
];

const BOOLEAN_KEYS: &[&str] = &[
    "object",
    "operation",
    "operand_type",
    "collection",
    "solver",
    "use_self",
    "use_hole_tolerant",
    "double_threshold",
    "material_mode",
    "use_boolean_collection",
];

const SUBSURF_KEYS: &[&str] = &[
    "levels",
    "render_levels",
    "quality",
    "subdivision_type",
    "uv_smooth",
    "boundary_smooth",
    "use_limit_surface",
    "use_creases",
    "use_custom_normals",
];

const MIRROR_KEYS: &[&str] = &[
    "use_axis",
    "use_bisect_axis",
    "use_bisect_flip_axis",
    "use_clip",
    "use_mirror_merge",
    "merge_threshold",
    "mirror_object",
    "use_mirror_u",
    "use_mirror_v",
    "use_mirror_vertex_groups",
];

const ARRAY_KEYS: &[&str] = &[
    "count",
    "fit_type",
    "curve",
    "use_relative_offset",
    "relative_offset_displace",
    "use_constant_offset",
    "constant_offset_displace",
    "use_object_offset",
    "offset_object",
    "use_merge_vertices",
    "merge_threshold",
    "use_merge_vertices_cap",
];

const SOLIDIFY_KEYS: &[&str] = &[
    "thickness",
    "offset",
    "use_rim",
    "use_rim_only",
    "use_even_offset",
    "use_quality_normals",
    "use_flat_faces",
    "use_thickness_angle_clamp",
    "thickness_clamp",
    "solidify_mode",
    "nonmanifold_thickness_mode",
    "nonmanifold_boundary_mode",
    "nonmanifold_merge_threshold",
    "material_offset",
    "material_offset_rim",
    "vertex_group",
    "invert_vertex_group",
    "thickness_vertex_group",
];

const BEVEL_KEYS: &[&str] = &[
    "width",
    "segments",
    "affect",
    "limit_method",
    "angle_limit",
    "use_clamp_overlap",
    "offset_type",
    "profile",
    "material",
    "loop_slide",
    "mark_seam",
    "mark_sharp",
    "harden_normals",
    "face_strength_mode",
    "miter_outer",
    "miter_inner",
    "spread",
    "vmesh_method",
    "use_custom_profile",
    "custom_profile",
];

const DISPLACE_KEYS: &[&str] = &[
    "strength",
    "mid_level",
    "direction",
    "space",
    "texture_coords",
    "texture_coords_object",
    "texture_coords_bone",
    "uv_layer",
    "vertex_group",
    "invert_vertex_group",
    "texture",
    "texture_type",
    "noise_scale",
    "noise_depth",
    "noise_basis",
    "noise_type",
    "noise_soft",
    "contrast",
    "intensity",
    "scale",
    "size",
    "detail",
    "roughness",
    "distortion",
    "phase",
    "wave_type",
    "wave_profile",
    "width",
    "height",
    "pixels",
];

const TRIANGULATE_KEYS: &[&str] = &[
    "quad_method",
    "ngon_method",
    "min_vertices",
    "keep_custom_normals",
];

#[derive(Clone, Copy)]
struct Bounds {
    min: [f64; 3],
    max: [f64; 3],
}

impl Bounds {
    fn validate(self) -> Result<()> {
        for axis in 0..3 {
            ensure!(
                self.min[axis].is_finite() && self.max[axis].is_finite(),
                "modifier: output bounds are not finite"
            );
            ensure!(
                self.min[axis].abs() <= MAX_COORD && self.max[axis].abs() <= MAX_COORD,
                "modifier: output bounds exceed supported coordinate range"
            );
            ensure!(
                self.min[axis] <= self.max[axis],
                "modifier: invalid output bounds"
            );
        }
        Ok(())
    }

    fn expand(self, amount: [f64; 3]) -> Result<Self> {
        let mut out = self;
        for (axis, delta) in amount.into_iter().enumerate() {
            ensure!(delta.is_finite(), "modifier: output bounds are not finite");
            out.min[axis] -= delta;
            out.max[axis] += delta;
        }
        out.validate()?;
        Ok(out)
    }

    fn corners(self) -> [[f64; 3]; 8] {
        [
            [self.min[0], self.min[1], self.min[2]],
            [self.max[0], self.min[1], self.min[2]],
            [self.min[0], self.max[1], self.min[2]],
            [self.max[0], self.max[1], self.min[2]],
            [self.min[0], self.min[1], self.max[2]],
            [self.max[0], self.min[1], self.max[2]],
            [self.min[0], self.max[1], self.max[2]],
            [self.max[0], self.max[1], self.max[2]],
        ]
    }
}

enum Plan {
    Modifier(Modifier),
    Triangulate,
}

pub(crate) fn apply(doc: &mut Document, name: &str, m: &Value) -> Result<()> {
    let index = object_index(doc, name)?;
    m.as_object().context("modifier: expected a JSON object")?;
    let kind = m
        .get("type")
        .and_then(Value::as_str)
        .context("modifier: missing type")?
        .to_ascii_uppercase();
    if let Some(value) = m.get("name") {
        ensure!(
            value.as_str().is_some_and(|name| !name.is_empty()),
            "modifier: 'name' must be a non-empty string"
        );
    }
    match kind.as_str() {
        "BOOLEAN" | "SUBSURF" | "MIRROR" | "ARRAY" | "SOLIDIFY" | "BEVEL" | "DISPLACE"
        | "TRIANGULATE" => {}
        _ => return Err(fallback(format!("modifier type '{kind}' is not supported"))),
    }
    if kind == "BOOLEAN" {
        validate_input(&doc.meshes[index].geometry)?;
        return apply_boolean(doc, index, m);
    }
    let plan = mesh_plan(doc, index, m)?;
    apply_plan(doc, index, plan)
}

fn mesh_plan(doc: &Document, index: usize, m: &Value) -> Result<Plan> {
    let g = &doc.meshes[index].geometry;
    let bounds = validate_input(g)?;
    match m["type"]
        .as_str()
        .unwrap_or_default()
        .to_ascii_uppercase()
        .as_str()
    {
        "SUBSURF" => parse_subsurf(m, g, bounds),
        "MIRROR" => parse_mirror(m, g, bounds),
        "ARRAY" => parse_array(doc, index, m, g, bounds),
        "SOLIDIFY" => parse_solidify(m, g, bounds),
        "BEVEL" => parse_bevel(m, g, bounds),
        "DISPLACE" => parse_displace(m, g, bounds),
        "TRIANGULATE" => parse_triangulate(m, g, bounds),
        _ => Err(fallback("unsupported mesh modifier")),
    }
}



fn object_index(doc: &Document, name: &str) -> Result<usize> {
    doc.meshes
        .iter()
        .position(|object| object.name == name)
        .with_context(|| format!("unknown object: {name}"))
}

fn validate_input(geometry: &Geometry) -> Result<Bounds> {
    let vertex_count = geometry.positions.len();
    let triangle_count = geometry.indices.len();
    ensure!(
        vertex_count <= MAX_ELEMENTS,
        "modifier: input vertex count exceeds the u32 index range"
    );
    ensure!(
        triangle_count
            .checked_mul(3)
            .is_some_and(|count| count <= MAX_ELEMENTS),
        "modifier: input topology exceeds the u32 index range"
    );
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for position in &geometry.positions {
        for (axis, &coord) in position.iter().enumerate() {
            ensure!(coord.is_finite(), "modifier: non-finite vertex coordinate");
            let value = f64::from(coord);
            ensure!(
                value.abs() <= MAX_COORD,
                "modifier: vertex coordinate exceeds supported bounds"
            );
            min[axis] = min[axis].min(value);
            max[axis] = max[axis].max(value);
        }
    }
    for triangle in &geometry.indices {
        for &vertex in triangle {
            ensure!(
                (vertex as usize) < vertex_count,
                "modifier: triangle index out of range"
            );
        }
    }
    if vertex_count == 0 {
        return Ok(Bounds {
            min: [0.0; 3],
            max: [0.0; 3],
        });
    }
    let bounds = Bounds { min, max };
    bounds.validate()?;
    Ok(bounds)
}

fn validate_output(geometry: &Geometry) -> Result<()> {
    let bounds = validate_input(geometry)?;
    bounds.validate()
}

fn check_counts(vertices: u64, triangles: u64, label: &str) -> Result<()> {
    ensure!(
        vertices <= MAX_ELEMENTS as u64,
        "modifier: {label} output vertex count exceeds the u32 index range"
    );
    ensure!(
        triangles <= MAX_ELEMENTS as u64,
        "modifier: {label} output triangle count exceeds the u32 index range"
    );
    Ok(())
}

fn check_topology_indices(indices: u64, label: &str) -> Result<()> {
    ensure!(
        indices <= MAX_ELEMENTS as u64,
        "modifier: {label} output topology exceeds the u32 index range"
    );
    Ok(())
}

fn check_keys(m: &Value, kind: &str, allowed: &[&str]) -> Result<()> {
    if let Some(map) = m.as_object() {
        for key in map.keys() {
            if !COMMON_KEYS.contains(&key.as_str()) && !allowed.contains(&key.as_str()) {
                return Err(fallback(format!(
                    "{kind} modifier property '{key}' is not supported"
                )));
            }
        }
    }
    Ok(())
}

fn bool_prop(p: &Value, key: &str, default: bool) -> Result<bool> {
    match p.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(value) => value
            .as_bool()
            .ok_or_else(|| anyhow!("modifier: '{key}' must be a boolean")),
    }
}

fn float_prop(p: &Value, key: &str, default: f32) -> Result<f32> {
    match p.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(value) => value_f32(value, key),
    }
}

fn value_f32(value: &Value, key: &str) -> Result<f32> {
    let number = value
        .as_f64()
        .ok_or_else(|| anyhow!("modifier: '{key}' must be a number"))?;
    let value = number as f32;
    ensure!(value.is_finite(), "modifier: '{key}' must be finite");
    Ok(value)
}

fn uint_prop(p: &Value, key: &str, default: u32, min: u32, max: u32) -> Result<u32> {
    match p.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(value) => {
            let number = value
                .as_u64()
                .ok_or_else(|| anyhow!("modifier: '{key}' must be an integer"))?;
            let number =
                u32::try_from(number).map_err(|_| anyhow!("modifier: '{key}' is out of range"))?;
            ensure!(
                (min..=max).contains(&number),
                "modifier: '{key}' must be {min}..{max}"
            );
            Ok(number)
        }
    }
}

fn int_prop(p: &Value, key: &str, default: i32, min: i32, max: i32) -> Result<i32> {
    match p.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(value) => {
            let number = value
                .as_i64()
                .ok_or_else(|| anyhow!("modifier: '{key}' must be an integer"))?;
            let number =
                i32::try_from(number).map_err(|_| anyhow!("modifier: '{key}' is out of range"))?;
            ensure!(
                (min..=max).contains(&number),
                "modifier: '{key}' must be {min}..{max}"
            );
            Ok(number)
        }
    }
}

fn string_prop(p: &Value, key: &str, default: &str) -> Result<String> {
    match p.get(key) {
        None | Some(Value::Null) => Ok(default.to_owned()),
        Some(value) => value
            .as_str()
            .map(str::to_owned)
            .ok_or_else(|| anyhow!("modifier: '{key}' must be a string")),
    }
}

fn vec3_prop(p: &Value, key: &str, default: [f32; 3]) -> Result<[f32; 3]> {
    match p.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(value) => {
            let items = value
                .as_array()
                .ok_or_else(|| anyhow!("modifier: '{key}' must be [x, y, z]"))?;
            ensure!(items.len() == 3, "modifier: '{key}' must be [x, y, z]");
            let mut out = default;
            for (slot, item) in out.iter_mut().zip(items) {
                let number = item
                    .as_f64()
                    .ok_or_else(|| anyhow!("modifier: '{key}' must contain numbers"))?
                    as f32;
                ensure!(
                    number.is_finite(),
                    "modifier: '{key}' must contain finite numbers"
                );
                *slot = number;
            }
            Ok(out)
        }
    }
}

fn bool3_prop(p: &Value, key: &str, default: [bool; 3]) -> Result<[bool; 3]> {
    match p.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(value) => {
            let items = value
                .as_array()
                .ok_or_else(|| anyhow!("modifier: '{key}' must be [x, y, z]"))?;
            ensure!(items.len() == 3, "modifier: '{key}' must be [x, y, z]");
            let mut out = default;
            for (slot, item) in out.iter_mut().zip(items) {
                *slot = item
                    .as_bool()
                    .ok_or_else(|| anyhow!("modifier: '{key}' must contain booleans"))?;
            }
            Ok(out)
        }
    }
}

fn opt_string_present(p: &Value, key: &str) -> Result<Option<String>> {
    match p.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_str()
            .map(|s| (!s.is_empty()).then(|| s.to_owned()))
            .ok_or_else(|| anyhow!("modifier: '{key}' must be a string or null")),
    }
}

fn parse_subsurf(m: &Value, geometry: &Geometry, bounds: Bounds) -> Result<Plan> {
    check_keys(m, "SUBSURF", SUBSURF_KEYS)?;
    let levels = uint_prop(m, "levels", 1, 0, 64)?;
    let _render_levels = if m.get("render_levels").is_some() {
        uint_prop(m, "render_levels", 2, 0, 64)?
    } else {
        2
    };
    let _quality = if m.get("quality").is_some() {
        uint_prop(m, "quality", 3, 0, 64)?
    } else {
        3
    };
    let subdivision = string_prop(m, "subdivision_type", "CATMULL_CLARK")?.to_ascii_uppercase();
    let simple = match subdivision.as_str() {
        "CATMULL_CLARK" => false,
        "SIMPLE" => true,
        _ => {
            return Err(fallback(format!(
                "SUBSURF subdivision_type '{subdivision}' is not supported"
            )));
        }
    };
    let _uv_smooth = string_prop(m, "uv_smooth", "PRESERVE_BOUNDARIES")?;
    let boundary = string_prop(m, "boundary_smooth", "ALL")?.to_ascii_uppercase();
    if boundary != "ALL" {
        return Err(fallback(format!(
            "SUBSURF boundary_smooth '{boundary}' is not supported"
        )));
    }
    if !bool_prop(m, "use_limit_surface", true)? {
        return Err(fallback("SUBSURF without limit surface is not supported"));
    }
    let _use_creases = bool_prop(m, "use_creases", true)?;
    if bool_prop(m, "use_custom_normals", false)? {
        return Err(fallback("SUBSURF custom normals are not supported"));
    }
    preflight_subsurf(geometry, bounds, levels)?;
    Ok(Plan::Modifier(Modifier::Subsurf(Subsurf {
        levels,
        simple,
    })))
}

pub(crate) fn subdivide(geometry: &Geometry, levels: u32) -> Result<Geometry> {
    preflight_subsurf(geometry, validate_input(geometry)?, levels)?;
    let op = Modifier::Subsurf(Subsurf {
        levels,
        simple: false,
    });
    // Avoid graphics context setup for the small meshes used in design loops.
    if geometry.indices.len() <= 4096 && levels <= 2 {
        run_modifier(&Engine::cpu(), geometry, &op)
    } else {
        execute_modifier(geometry, &op)
    }
}

fn preflight_subsurf(geometry: &Geometry, bounds: Bounds, levels: u32) -> Result<()> {
    bounds.validate()?;
    if geometry.positions.is_empty() || geometry.indices.is_empty() || levels == 0 {
        return Ok(());
    }
    let mut vertices = geometry.positions.len() as u64;
    let mut faces = geometry.indices.len() as u64;
    for level in 0..levels {
        let edge_factor = if level == 0 { 3 } else { 4 };
        let edges = faces
            .checked_mul(edge_factor)
            .ok_or_else(|| anyhow!("modifier: SUBSURF vertex count overflow"))?;
        vertices = vertices
            .checked_add(edges)
            .and_then(|value| value.checked_add(faces))
            .ok_or_else(|| anyhow!("modifier: SUBSURF vertex count overflow"))?;
        let face_factor = if level == 0 { 3 } else { 4 };
        faces = faces
            .checked_mul(face_factor)
            .ok_or_else(|| anyhow!("modifier: SUBSURF face count overflow"))?;
        let triangles = faces
            .checked_mul(2)
            .ok_or_else(|| anyhow!("modifier: SUBSURF face count overflow"))?;
        let indices = faces
            .checked_mul(4)
            .ok_or_else(|| anyhow!("modifier: SUBSURF index count overflow"))?;
        check_counts(vertices, triangles, "SUBSURF")?;
        ensure!(
            faces <= MAX_ELEMENTS as u64,
            "modifier: SUBSURF output faces exceed the u32 index range"
        );
        check_topology_indices(indices, "SUBSURF")?;
    }
    Ok(())
}

fn parse_mirror(m: &Value, geometry: &Geometry, bounds: Bounds) -> Result<Plan> {
    check_keys(m, "MIRROR", MIRROR_KEYS)?;
    let axes = bool3_prop(m, "use_axis", [true, false, false])?;
    let bisect_axes = bool3_prop(m, "use_bisect_axis", [false; 3])?;
    let flip_axes = bool3_prop(m, "use_bisect_flip_axis", [false; 3])?;
    if flip_axes.iter().any(|&flip| flip) {
        return Err(fallback("MIRROR bisect flip axis is not supported"));
    }
    let bisect = bisect_axes.iter().any(|&on| on);
    let _use_clip = bool_prop(m, "use_clip", false)?;
    let merge_enabled = bool_prop(m, "use_mirror_merge", true)?;
    let threshold = float_prop(m, "merge_threshold", 0.001)?;
    ensure!(
        threshold >= 0.0,
        "modifier: MIRROR merge_threshold must be non-negative"
    );
    if let Some(name) = opt_string_present(m, "mirror_object")? {
        return Err(fallback(format!(
            "MIRROR mirror_object '{name}' is not supported"
        )));
    }
    let _ = bool_prop(m, "use_mirror_u", false)?;
    let _ = bool_prop(m, "use_mirror_v", false)?;
    let _ = bool_prop(m, "use_mirror_vertex_groups", false)?;
    let merge = if merge_enabled {
        ensure!(
            threshold > 0.0,
            "modifier: MIRROR merge_threshold must be positive when merging"
        );
        Some(threshold)
    } else {
        None
    };
    preflight_mirror(geometry, bounds, axes, bisect_axes)?;
    Ok(Plan::Modifier(Modifier::Mirror(Mirror {
        axes,
        bisect,
        merge,
    })))
}

fn preflight_mirror(
    geometry: &Geometry,
    bounds: Bounds,
    axes: [bool; 3],
    bisect_axes: [bool; 3],
) -> Result<()> {
    bounds.validate()?;
    if geometry.positions.is_empty() || geometry.indices.is_empty() {
        return Ok(());
    }
    let active = axes.iter().filter(|&&on| on).count();
    if active == 0 {
        return Ok(());
    }
    let copies = 1u64 << active;
    let bisects = axes
        .iter()
        .zip(bisect_axes.iter())
        .filter(|(axis, bisect)| **axis && **bisect)
        .count() as u64;
    let vertices = geometry.positions.len() as u64;
    let triangles = geometry.indices.len() as u64;
    let extra_vertices = triangles
        .checked_mul(3)
        .and_then(|value| value.checked_mul(bisects))
        .ok_or_else(|| anyhow!("modifier: MIRROR vertex count overflow"))?;
    let clipped_vertices = vertices
        .checked_add(extra_vertices)
        .ok_or_else(|| anyhow!("modifier: MIRROR vertex count overflow"))?;
    let out_vertices = clipped_vertices
        .checked_mul(copies)
        .ok_or_else(|| anyhow!("modifier: MIRROR vertex count overflow"))?;
    let clipped_triangles = triangles
        .checked_mul(1 + bisects)
        .ok_or_else(|| anyhow!("modifier: MIRROR triangle count overflow"))?;
    let out_triangles = clipped_triangles
        .checked_mul(copies)
        .ok_or_else(|| anyhow!("modifier: MIRROR triangle count overflow"))?;
    let poly_indices = triangles
        .checked_mul(3 + bisects)
        .and_then(|value| value.checked_mul(copies))
        .ok_or_else(|| anyhow!("modifier: MIRROR index count overflow"))?;
    check_counts(out_vertices, out_triangles, "MIRROR")?;
    check_topology_indices(poly_indices, "MIRROR")?;
    let mut out = bounds;
    for (axis, enabled) in axes.into_iter().enumerate() {
        if enabled {
            let reach = out.min[axis].abs().max(out.max[axis].abs());
            out.min[axis] = -reach;
            out.max[axis] = reach;
        }
    }
    out.validate()
}

fn parse_array(
    doc: &Document,
    owner_index: usize,
    m: &Value,
    geometry: &Geometry,
    bounds: Bounds,
) -> Result<Plan> {
    check_keys(m, "ARRAY", ARRAY_KEYS)?;
    let count = uint_prop(m, "count", 2, 1, u32::MAX)?;
    let fit_type = string_prop(m, "fit_type", "FIXED_COUNT")?.to_ascii_uppercase();
    if fit_type != "FIXED_COUNT" {
        return Err(fallback(format!(
            "ARRAY fit_type '{fit_type}' is not supported"
        )));
    }
    if let Some(name) = opt_string_present(m, "curve")? {
        return Err(fallback(format!("ARRAY curve '{name}' is not supported")));
    }
    let relative = if bool_prop(m, "use_relative_offset", true)? {
        vec3_prop(m, "relative_offset_displace", [1.0, 0.0, 0.0])?
    } else {
        let _ = vec3_prop(m, "relative_offset_displace", [1.0, 0.0, 0.0])?;
        [0.0; 3]
    };
    let constant = if bool_prop(m, "use_constant_offset", false)? {
        vec3_prop(m, "constant_offset_displace", [0.0; 3])?
    } else {
        let _ = vec3_prop(m, "constant_offset_displace", [0.0; 3])?;
        [0.0; 3]
    };
    let object = if bool_prop(m, "use_object_offset", false)? {
        let offset_name = opt_string_present(m, "offset_object")?
            .ok_or_else(|| anyhow!("modifier: ARRAY object offset requires offset_object"))?;
        let offset_index = object_index(doc, &offset_name)?;
        let owner_world = doc.meshes[owner_index].transform.matrix();
        ensure!(
            owner_world.determinant().is_normal(),
            "modifier: ARRAY owner transform is singular"
        );
        let offset_world = doc.meshes[offset_index].transform.matrix();
        ensure!(
            offset_world.determinant().is_normal(),
            "modifier: ARRAY offset object transform is singular"
        );
        let local = owner_world.inverse() * offset_world;
        ensure!(
            local.is_finite(),
            "modifier: ARRAY offset transform is not finite"
        );
        local
    } else {
        if let Some(name) = opt_string_present(m, "offset_object")? {
            return Err(fallback(format!(
                "ARRAY offset_object '{name}' is not supported without use_object_offset"
            )));
        }
        Mat4::IDENTITY
    };
    let merge_enabled = bool_prop(m, "use_merge_vertices", false)?;
    let threshold = float_prop(m, "merge_threshold", 0.01)?;
    ensure!(
        threshold >= 0.0,
        "modifier: ARRAY merge_threshold must be non-negative"
    );
    let merge = if merge_enabled {
        ensure!(
            threshold > 0.0,
            "modifier: ARRAY merge_threshold must be positive when merging"
        );
        Some(threshold)
    } else {
        None
    };
    if bool_prop(m, "use_merge_vertices_cap", false)? {
        return Err(fallback("ARRAY use_merge_vertices_cap is not supported"));
    }
    preflight_array(geometry, bounds, count, constant, relative, object)?;
    Ok(Plan::Modifier(Modifier::Array(Array {
        count,
        constant: Vec3::from_array(constant),
        relative: Vec3::from_array(relative),
        object,
        merge,
    })))
}

fn transform_point_f64(matrix: &Mat4, point: [f64; 3]) -> [f64; 3] {
    let columns = matrix.to_cols_array_2d();
    [
        f64::from(columns[0][0]) * point[0]
            + f64::from(columns[1][0]) * point[1]
            + f64::from(columns[2][0]) * point[2]
            + f64::from(columns[3][0]),
        f64::from(columns[0][1]) * point[0]
            + f64::from(columns[1][1]) * point[1]
            + f64::from(columns[2][1]) * point[2]
            + f64::from(columns[3][1]),
        f64::from(columns[0][2]) * point[0]
            + f64::from(columns[1][2]) * point[1]
            + f64::from(columns[2][2]) * point[2]
            + f64::from(columns[3][2]),
    ]
}

fn preflight_array(
    geometry: &Geometry,
    bounds: Bounds,
    count: u32,
    constant: [f32; 3],
    relative: [f32; 3],
    object: Mat4,
) -> Result<()> {
    bounds.validate()?;
    if geometry.positions.is_empty() || geometry.indices.is_empty() {
        return Ok(());
    }
    let vertices = (geometry.positions.len() as u64)
        .checked_mul(u64::from(count))
        .ok_or_else(|| anyhow!("modifier: ARRAY vertex count overflow"))?;
    let triangles = (geometry.indices.len() as u64)
        .checked_mul(u64::from(count))
        .ok_or_else(|| anyhow!("modifier: ARRAY triangle count overflow"))?;
    let indices = triangles
        .checked_mul(3)
        .ok_or_else(|| anyhow!("modifier: ARRAY index count overflow"))?;
    check_counts(vertices, triangles, "ARRAY")?;
    check_topology_indices(indices, "ARRAY")?;
    let mut base_offset = [0.0f64; 3];
    for axis in 0..3 {
        let size = bounds.max[axis] - bounds.min[axis];
        let value = f64::from(constant[axis]) + f64::from(relative[axis]) * size;
        ensure!(
            value.is_finite() && value.abs() <= f64::from(f32::MAX),
            "modifier: ARRAY offset is not finite"
        );
        base_offset[axis] = value;
    }
    let offset = Vec3::from_array([
        base_offset[0] as f32,
        base_offset[1] as f32,
        base_offset[2] as f32,
    ]);
    let step = Mat4::from_translation(offset) * object;
    ensure!(step.is_finite(), "modifier: ARRAY transform is not finite");
    if count <= 4096 {
        let mut transform = Mat4::IDENTITY;
        for _ in 0..count {
            for corner in bounds.corners() {
                let point = transform_point_f64(&transform, corner);
                for value in point {
                    ensure!(
                        value.is_finite() && value.abs() <= MAX_COORD,
                        "modifier: ARRAY output bounds exceed supported coordinate range"
                    );
                }
            }
            transform *= step;
            ensure!(transform.is_finite(), "modifier: ARRAY transform overflow");
        }
        return Ok(());
    }
    let columns = step.to_cols_array_2d();
    let mut norm = 0.0f64;
    let mut translation = 0.0f64;
    let rows = [
        [columns[0][0], columns[1][0], columns[2][0], columns[3][0]],
        [columns[0][1], columns[1][1], columns[2][1], columns[3][1]],
        [columns[0][2], columns[1][2], columns[2][2], columns[3][2]],
    ];
    for row in rows {
        let row_sum: f64 = row[..3].iter().map(|value| f64::from(*value).abs()).sum();
        norm = norm.max(row_sum);
        translation = translation.max(f64::from(row[3]).abs());
    }
    let max_input = bounds
        .min
        .iter()
        .chain(bounds.max.iter())
        .fold(0.0f64, |acc, value| acc.max(value.abs()));
    let count_f = f64::from(count);
    let reach = if norm <= 1.0 {
        max_input + translation * count_f
    } else {
        let log_growth = norm.ln() * count_f;
        if log_growth > 700.0 {
            f64::INFINITY
        } else {
            let growth = log_growth.exp();
            max_input * growth + translation * growth / (norm - 1.0)
        }
    };
    ensure!(
        reach.is_finite() && reach <= MAX_COORD,
        "modifier: ARRAY output bounds exceed supported coordinate range"
    );
    Ok(())
}

fn parse_solidify(m: &Value, geometry: &Geometry, bounds: Bounds) -> Result<Plan> {
    check_keys(m, "SOLIDIFY", SOLIDIFY_KEYS)?;
    let thickness = float_prop(m, "thickness", 0.01)?;
    if thickness < 0.0 {
        return Err(fallback("SOLIDIFY negative thickness is not supported"));
    }
    let offset = float_prop(m, "offset", -1.0)?;
    let rim = bool_prop(m, "use_rim", true)?;
    if bool_prop(m, "use_rim_only", false)? {
        return Err(fallback("SOLIDIFY use_rim_only is not supported"));
    }
    if bool_prop(m, "use_even_offset", false)? {
        return Err(fallback("SOLIDIFY use_even_offset is not supported"));
    }
    if bool_prop(m, "use_quality_normals", false)? {
        return Err(fallback("SOLIDIFY use_quality_normals is not supported"));
    }
    if bool_prop(m, "use_flat_faces", false)? {
        return Err(fallback("SOLIDIFY use_flat_faces is not supported"));
    }
    if bool_prop(m, "use_thickness_angle_clamp", false)? {
        return Err(fallback(
            "SOLIDIFY use_thickness_angle_clamp is not supported",
        ));
    }
    if float_prop(m, "thickness_clamp", 0.0)?.abs() > 0.0 {
        return Err(fallback("SOLIDIFY thickness_clamp is not supported"));
    }
    let mode = string_prop(m, "solidify_mode", "EXTRUDE")?.to_ascii_uppercase();
    if mode != "EXTRUDE" {
        return Err(fallback(format!(
            "SOLIDIFY solidify_mode '{mode}' is not supported"
        )));
    }
    let _ = string_prop(m, "nonmanifold_thickness_mode", "FIXED")?;
    let _ = string_prop(m, "nonmanifold_boundary_mode", "NONE")?;
    let _ = float_prop(m, "nonmanifold_merge_threshold", 0.0001)?;
    let _ = int_prop(m, "material_offset", 0, -32768, 32767)?;
    let _ = int_prop(m, "material_offset_rim", 0, -32768, 32767)?;
    if let Some(name) = opt_string_present(m, "vertex_group")? {
        return Err(fallback(format!(
            "SOLIDIFY vertex_group '{name}' is not supported"
        )));
    }
    let _ = bool_prop(m, "invert_vertex_group", false)?;
    let _ = float_prop(m, "thickness_vertex_group", 0.0)?;
    preflight_solidify(geometry, bounds, thickness, offset, rim)?;
    Ok(Plan::Modifier(Modifier::Solidify(Solidify {
        thickness,
        offset,
        rim,
    })))
}

fn boundary_edge_count(geometry: &Geometry) -> u64 {
    let mut counts: HashMap<(u32, u32), u8> = HashMap::new();
    for triangle in &geometry.indices {
        for (a, b) in [
            (triangle[0], triangle[1]),
            (triangle[1], triangle[2]),
            (triangle[2], triangle[0]),
        ] {
            if a == b {
                continue;
            }
            let key = if a < b { (a, b) } else { (b, a) };
            let entry = counts.entry(key).or_insert(0);
            *entry = entry.saturating_add(1);
        }
    }
    counts.values().filter(|&&count| count == 1).count() as u64
}

fn preflight_solidify(
    geometry: &Geometry,
    bounds: Bounds,
    thickness: f32,
    offset: f32,
    rim: bool,
) -> Result<()> {
    let shift = f64::from(thickness) * (0.5 + 0.5 * f64::from(offset.abs()));
    bounds.expand([shift; 3])?;
    if geometry.positions.is_empty() || geometry.indices.is_empty() {
        return Ok(());
    }
    let vertices = (geometry.positions.len() as u64)
        .checked_mul(2)
        .ok_or_else(|| anyhow!("modifier: SOLIDIFY vertex count overflow"))?;
    let triangles_in = geometry.indices.len() as u64;
    let rim_edges = if rim {
        boundary_edge_count(geometry)
    } else {
        0
    };
    let faces = triangles_in
        .checked_mul(2)
        .and_then(|value| value.checked_add(rim_edges))
        .ok_or_else(|| anyhow!("modifier: SOLIDIFY face count overflow"))?;
    let triangles = triangles_in
        .checked_mul(2)
        .and_then(|value| value.checked_add(rim_edges.checked_mul(2)?))
        .ok_or_else(|| anyhow!("modifier: SOLIDIFY triangle count overflow"))?;
    let indices = triangles_in
        .checked_mul(6)
        .and_then(|value| value.checked_add(rim_edges.checked_mul(4)?))
        .ok_or_else(|| anyhow!("modifier: SOLIDIFY index count overflow"))?;
    ensure!(
        faces <= MAX_ELEMENTS as u64,
        "modifier: SOLIDIFY output faces exceed the u32 index range"
    );
    check_counts(vertices, triangles, "SOLIDIFY")?;
    check_topology_indices(indices, "SOLIDIFY")
}

fn parse_bevel(m: &Value, geometry: &Geometry, bounds: Bounds) -> Result<Plan> {
    check_keys(m, "BEVEL", BEVEL_KEYS)?;
    let width = float_prop(m, "width", 0.1)?;
    ensure!(width > 0.0, "modifier: BEVEL width must be positive");
    let segments = uint_prop(m, "segments", 1, 1, u32::MAX)?;
    let affect = string_prop(m, "affect", "EDGES")?.to_ascii_uppercase();
    let mode = match affect.as_str() {
        "EDGES" => BevelMode::Edges,
        "VERTICES" => BevelMode::Vertices,
        _ => {
            return Err(fallback(format!(
                "BEVEL affect '{affect}' is not supported"
            )));
        }
    };
    let limit = string_prop(m, "limit_method", "ANGLE")?.to_ascii_uppercase();
    match limit.as_str() {
        "NONE" | "ANGLE" => {}
        _ => {
            return Err(fallback(format!(
                "BEVEL limit_method '{limit}' is not supported"
            )));
        }
    }
    let _angle_limit = float_prop(m, "angle_limit", 30.0)?;
    let offset_type = string_prop(m, "offset_type", "OFFSET")?.to_ascii_uppercase();
    if !matches!(offset_type.as_str(), "OFFSET" | "WIDTH") {
        return Err(fallback(format!(
            "BEVEL offset_type '{offset_type}' is not supported"
        )));
    }
    let profile = float_prop(m, "profile", 0.5)?;
    if (profile - 0.5).abs() > 1e-6 {
        return Err(fallback("BEVEL custom profile is not supported"));
    }
    let _ = int_prop(m, "material", -1, -1, 32767)?;
    let _ = bool_prop(m, "loop_slide", true)?;
    let _ = bool_prop(m, "mark_seam", false)?;
    let _ = bool_prop(m, "mark_sharp", false)?;
    let _ = bool_prop(m, "use_clamp_overlap", true)?;
    if bool_prop(m, "harden_normals", false)? {
        return Err(fallback("BEVEL harden_normals is not supported"));
    }
    let strength_mode = string_prop(m, "face_strength_mode", "NONE")?.to_ascii_uppercase();
    if strength_mode != "NONE" {
        return Err(fallback(format!(
            "BEVEL face_strength_mode '{strength_mode}' is not supported"
        )));
    }
    let miter_outer = string_prop(m, "miter_outer", "MITER_SHARP")?.to_ascii_uppercase();
    if miter_outer != "MITER_SHARP" {
        return Err(fallback(format!(
            "BEVEL miter_outer '{miter_outer}' is not supported"
        )));
    }
    let miter_inner = string_prop(m, "miter_inner", "MITER_SHARP")?.to_ascii_uppercase();
    if miter_inner != "MITER_SHARP" {
        return Err(fallback(format!(
            "BEVEL miter_inner '{miter_inner}' is not supported"
        )));
    }
    let spread = float_prop(m, "spread", 0.1)?;
    if (spread - 0.1).abs() > 1e-6 {
        return Err(fallback("BEVEL spread is not supported"));
    }
    let vmesh = string_prop(m, "vmesh_method", "ADJ")?.to_ascii_uppercase();
    if vmesh != "ADJ" {
        return Err(fallback(format!(
            "BEVEL vmesh_method '{vmesh}' is not supported"
        )));
    }
    if bool_prop(m, "use_custom_profile", false)?
        || m.get("custom_profile")
            .is_some_and(|value| !value.is_null())
    {
        return Err(fallback("BEVEL custom profile is not supported"));
    }
    preflight_bevel(geometry, bounds, width, segments)?;
    Ok(Plan::Modifier(Modifier::Bevel(Bevel {
        width,
        segments,
        mode,
    })))
}

fn preflight_bevel(geometry: &Geometry, bounds: Bounds, width: f32, segments: u32) -> Result<()> {
    bounds.expand([f64::from(width) * 4.0; 3])?;
    if geometry.positions.is_empty() || geometry.indices.is_empty() {
        return Ok(());
    }
    let triangles = geometry.indices.len() as u64;
    let segments = u64::from(segments);
    let vertices = triangles
        .checked_mul(3)
        .and_then(|value| value.checked_mul(segments))
        .ok_or_else(|| anyhow!("modifier: BEVEL vertex count overflow"))?;
    let out_triangles = triangles
        .checked_mul(8)
        .and_then(|value| value.checked_mul(segments))
        .ok_or_else(|| anyhow!("modifier: BEVEL triangle count overflow"))?;
    let indices = out_triangles
        .checked_mul(3)
        .ok_or_else(|| anyhow!("modifier: BEVEL index count overflow"))?;
    check_counts(vertices, out_triangles, "BEVEL")?;
    check_topology_indices(indices, "BEVEL")
}

fn parse_displace(m: &Value, geometry: &Geometry, bounds: Bounds) -> Result<Plan> {
    check_keys(m, "DISPLACE", DISPLACE_KEYS)?;
    let strength = float_prop(m, "strength", 1.0)?;
    let mid_level = float_prop(m, "mid_level", 0.5)?;
    let direction_name = string_prop(m, "direction", "NORMAL")?.to_ascii_uppercase();
    let direction = match direction_name.as_str() {
        "NORMAL" => Direction::Normal,
        "X" => Direction::X,
        "Y" => Direction::Y,
        "Z" => Direction::Z,
        _ => {
            return Err(fallback(format!(
                "DISPLACE direction '{direction_name}' is not supported"
            )));
        }
    };
    let space = string_prop(m, "space", "LOCAL")?.to_ascii_uppercase();
    if space != "LOCAL" {
        return Err(fallback(format!(
            "DISPLACE space '{space}' is not supported"
        )));
    }
    let coords = string_prop(m, "texture_coords", "LOCAL")?.to_ascii_uppercase();
    if coords != "LOCAL" {
        return Err(fallback(format!(
            "DISPLACE texture_coords '{coords}' is not supported"
        )));
    }
    if let Some(name) = opt_string_present(m, "texture_coords_object")? {
        return Err(fallback(format!(
            "DISPLACE texture_coords_object '{name}' is not supported"
        )));
    }
    if let Some(name) = opt_string_present(m, "texture_coords_bone")? {
        return Err(fallback(format!(
            "DISPLACE texture_coords_bone '{name}' is not supported"
        )));
    }
    if let Some(name) = opt_string_present(m, "uv_layer")? {
        return Err(fallback(format!(
            "DISPLACE uv_layer '{name}' is not supported"
        )));
    }
    if let Some(name) = opt_string_present(m, "vertex_group")? {
        return Err(fallback(format!(
            "DISPLACE vertex_group '{name}' is not supported"
        )));
    }
    let _ = bool_prop(m, "invert_vertex_group", false)?;
    for key in [
        "noise_basis",
        "noise_type",
        "noise_soft",
        "contrast",
        "intensity",
        "wave_profile",
    ] {
        if let Some(value) = m.get(key)
            && !value.is_null()
            && value.as_str().is_none()
            && value.as_bool().is_none()
        {
            let _ = value_f32(value, key)?;
        }
    }
    let (texture, tex_min, tex_max) = parse_displace_texture(m)?;
    preflight_displace(
        geometry,
        bounds,
        strength,
        mid_level,
        direction,
        &texture,
        (tex_min, tex_max),
    )?;
    Ok(Plan::Modifier(Modifier::Displace(Displace {
        texture,
        direction,
        strength,
        midlevel: mid_level,
    })))
}

fn texture_object_kind(desc: &Value) -> Result<String> {
    if let Some(value) = desc.get("type").or_else(|| desc.get("texture_type"))
        && !value.is_null()
    {
        return value
            .as_str()
            .map(str::to_ascii_uppercase)
            .ok_or_else(|| anyhow!("modifier: texture type must be a string"));
    }
    if desc.get("pixels").is_some() || desc.get("width").is_some() {
        Ok("IMAGE".to_owned())
    } else if desc.get("distortion").is_some() || desc.get("wave_type").is_some() {
        Ok("WAVE".to_owned())
    } else if desc.get("distance_metric").is_some() {
        Ok("VORONOI".to_owned())
    } else {
        Ok("CLOUDS".to_owned())
    }
}

fn parse_displace_texture(m: &Value) -> Result<(Texture, f64, f64)> {
    if let Some(texture) = m.get("texture")
        && !texture.is_null()
    {
        return match texture {
            Value::String(name) => texture_from_name(name, m),
            Value::Object(_) => {
                let kind = texture_object_kind(texture)?;
                build_texture(&kind, texture, m)
            }
            _ => bail!("modifier: 'texture' must be a texture name or object"),
        };
    }
    let kind = match m.get("texture_type") {
        Some(value) if !value.is_null() => value
            .as_str()
            .map(str::to_ascii_uppercase)
            .ok_or_else(|| anyhow!("modifier: 'texture_type' must be a string"))?,
        _ => "CLOUDS".to_owned(),
    };
    build_texture(&kind, &Value::Null, m)
}

fn texture_from_name(name: &str, outer: &Value) -> Result<(Texture, f64, f64)> {
    let lower = name.to_ascii_lowercase();
    let kind = if lower.contains("cloud") || lower.contains("noise") {
        "CLOUDS".to_owned()
    } else if lower.contains("voronoi") || lower.contains("cell") {
        "VORONOI".to_owned()
    } else if lower.contains("wave") || lower.contains("wood") || lower.contains("marble") {
        "WAVE".to_owned()
    } else if lower.contains("image") || lower.contains("height") {
        "IMAGE".to_owned()
    } else if let Some(value) = outer.get("texture_type").and_then(Value::as_str) {
        value.to_ascii_uppercase()
    } else {
        return Err(fallback(format!(
            "DISPLACE texture '{name}' is not supported"
        )));
    };
    build_texture(&kind, &Value::Null, outer)
}

fn texture_number(desc: &Value, outer: &Value, keys: &[&str], default: f32) -> Result<f32> {
    for key in keys {
        if let Some(value) = desc.get(*key).or_else(|| outer.get(*key))
            && !value.is_null()
        {
            return value_f32(value, key);
        }
    }
    Ok(default)
}

fn texture_uint(desc: &Value, outer: &Value, keys: &[&str]) -> Result<Option<u32>> {
    for key in keys {
        if let Some(value) = desc.get(*key).or_else(|| outer.get(*key))
            && !value.is_null()
        {
            let number = value
                .as_u64()
                .ok_or_else(|| anyhow!("modifier: '{key}' must be an integer"))?;
            return Ok(Some(
                u32::try_from(number).map_err(|_| anyhow!("modifier: '{key}' is out of range"))?,
            ));
        }
    }
    Ok(None)
}

fn build_texture(kind: &str, desc: &Value, outer: &Value) -> Result<(Texture, f64, f64)> {
    match kind.to_ascii_uppercase().as_str() {
        "CLOUDS" | "NOISE" | "CLOUDS_TEXTURE" | "NOISE_TEXTURE" => {
            let scale = texture_number(desc, outer, &["noise_scale", "scale", "size"], 1.0)?;
            let detail_value = texture_number(desc, outer, &["noise_depth", "detail"], 2.0)?;
            ensure!(
                detail_value >= 0.0 && detail_value.fract().abs() < 1e-6 && detail_value <= 15.0,
                "modifier: DISPLACE noise detail must be an integer from 0 to 15"
            );
            let detail = detail_value as u32;
            let roughness = texture_number(desc, outer, &["roughness"], 0.5)?;
            ensure!(
                (0.0..=1.0).contains(&roughness),
                "modifier: DISPLACE roughness must be between 0 and 1"
            );
            Ok((
                Texture::Noise {
                    scale,
                    detail,
                    roughness,
                },
                0.0,
                1.0,
            ))
        }
        "VORONOI" | "CELLS" | "VORONOI_TEXTURE" | "CELL_TEXTURE" => {
            let scale = texture_number(desc, outer, &["noise_scale", "scale", "size"], 1.0)?;
            Ok((Texture::Voronoi { scale }, 0.0, 2.0))
        }
        "WOOD" | "MARBLE" | "WAVE" | "WAVE_TEXTURE" | "WOOD_TEXTURE" | "MARBLE_TEXTURE" => {
            if let Some(wave_type) = desc
                .get("wave_type")
                .or_else(|| outer.get("wave_type"))
                .and_then(Value::as_str)
                && wave_type.eq_ignore_ascii_case("RINGS")
            {
                return Err(fallback("DISPLACE wave RINGS texture is not supported"));
            }
            let scale = texture_number(desc, outer, &["noise_scale", "scale", "size"], 1.0)?;
            let distortion = texture_number(desc, outer, &["distortion", "noise_distortion"], 0.0)?;
            let phase = texture_number(desc, outer, &["phase"], 0.0)?;
            Ok((
                Texture::Wave {
                    scale,
                    distortion,
                    phase,
                },
                0.0,
                1.0,
            ))
        }
        "IMAGE" | "HEIGHT" | "HEIGHT_TEXTURE" | "IMAGE_TEXTURE" => {
            let size = desc.get("size").or_else(|| outer.get("size"));
            let mut width = texture_uint(desc, outer, &["width"])?;
            let mut height = texture_uint(desc, outer, &["height"])?;
            if (width.is_none() || height.is_none())
                && let Some(Value::Array(items)) = size
                && items.len() == 2
            {
                if width.is_none() {
                    let value = items[0]
                        .as_u64()
                        .ok_or_else(|| anyhow!("modifier: texture size must be integers"))?;
                    width = Some(
                        u32::try_from(value)
                            .map_err(|_| anyhow!("modifier: texture size is out of range"))?,
                    );
                }
                if height.is_none() {
                    let value = items[1]
                        .as_u64()
                        .ok_or_else(|| anyhow!("modifier: texture size must be integers"))?;
                    height = Some(
                        u32::try_from(value)
                            .map_err(|_| anyhow!("modifier: texture size is out of range"))?,
                    );
                }
            }
            let width = width
                .ok_or_else(|| fallback("DISPLACE image texture requires width and height"))?;
            let height = height
                .ok_or_else(|| fallback("DISPLACE image texture requires width and height"))?;
            ensure!(width > 0 && height > 0, "modifier: invalid texture size");
            let count = width
                .checked_mul(height)
                .ok_or_else(|| anyhow!("modifier: texture size overflow"))?;
            let pixels = desc
                .get("pixels")
                .or_else(|| outer.get("pixels"))
                .ok_or_else(|| fallback("DISPLACE image texture requires pixels"))?
                .as_array()
                .ok_or_else(|| anyhow!("modifier: texture pixels must be an array"))?;
            ensure!(
                pixels.len() as u64 == u64::from(count),
                "modifier: texture pixel count does not match size"
            );
            let mut values = Vec::with_capacity(pixels.len());
            let mut min = f64::INFINITY;
            let mut max = f64::NEG_INFINITY;
            for pixel in pixels {
                let value = value_f32(pixel, "pixels")?;
                min = min.min(f64::from(value));
                max = max.max(f64::from(value));
                values.push(value);
            }
            Ok((
                Texture::Height {
                    size: [width, height],
                    pixels: values,
                },
                min,
                max,
            ))
        }
        other => Err(fallback(format!(
            "DISPLACE texture type '{other}' is not supported"
        ))),
    }
}

fn preflight_displace(
    geometry: &Geometry,
    bounds: Bounds,
    strength: f32,
    mid_level: f32,
    direction: Direction,
    texture: &Texture,
    texture_range: (f64, f64),
) -> Result<()> {
    if geometry.positions.is_empty() || geometry.indices.is_empty() {
        return Ok(());
    }
    if let Texture::Height { pixels, .. } = texture {
        ensure!(
            pixels.iter().all(|value| value.is_finite()),
            "modifier: texture pixels must be finite"
        );
    }
    let (lo, hi) = match texture {
        Texture::Noise { .. } => (0.0, 1.0),
        Texture::Voronoi { .. } => (0.0, 2.0),
        Texture::Wave { .. } => (0.0, 1.0),
        Texture::Height { .. } => texture_range,
    };
    let deviation = (f64::from(mid_level) - lo)
        .abs()
        .max((hi - f64::from(mid_level)).abs());
    let amount = f64::from(strength.abs()) * deviation;
    let expand = match direction {
        Direction::Normal => [amount; 3],
        Direction::X => [amount, 0.0, 0.0],
        Direction::Y => [0.0, amount, 0.0],
        Direction::Z => [0.0, 0.0, amount],
    };
    bounds.expand(expand)?;
    Ok(())
}

fn parse_triangulate(m: &Value, geometry: &Geometry, bounds: Bounds) -> Result<Plan> {
    check_keys(m, "TRIANGULATE", TRIANGULATE_KEYS)?;
    let quad = string_prop(m, "quad_method", "BEAUTY")?.to_ascii_uppercase();
    if !matches!(
        quad.as_str(),
        "BEAUTY" | "FIXED" | "ALTERNATE" | "SHORTEST_DIAGONAL" | "SHORT_EDGE" | "LONG_EDGE"
    ) {
        return Err(fallback(format!(
            "TRIANGULATE quad_method '{quad}' is not supported"
        )));
    }
    let ngon = string_prop(m, "ngon_method", "BEAUTY")?.to_ascii_uppercase();
    if !matches!(ngon.as_str(), "BEAUTY" | "CLIP" | "EAR_CLIP") {
        return Err(fallback(format!(
            "TRIANGULATE ngon_method '{ngon}' is not supported"
        )));
    }
    let _min_vertices = uint_prop(m, "min_vertices", 4, 3, u32::MAX)?;
    if bool_prop(m, "keep_custom_normals", false)? {
        return Err(fallback("TRIANGULATE keep_custom_normals is not supported"));
    }
    bounds.validate()?;
    validate_input(geometry)?;
    Ok(Plan::Triangulate)
}

fn apply_boolean(doc: &mut Document, target_index: usize, m: &Value) -> Result<()> {
    check_keys(m, "BOOLEAN", BOOLEAN_KEYS)?;
    let operand_type = string_prop(m, "operand_type", "OBJECT")?.to_ascii_uppercase();
    if operand_type != "OBJECT" {
        return Err(fallback(format!(
            "BOOLEAN operand_type '{operand_type}' is not supported"
        )));
    }
    if m.get("use_boolean_collection")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        return Err(fallback("BOOLEAN collection operands are not supported"));
    }
    if m.get("collection").is_some_and(|value| !value.is_null()) {
        return Err(fallback("BOOLEAN collection operands are not supported"));
    }
    let solver = string_prop(m, "solver", "EXACT")?.to_ascii_uppercase();
    if !matches!(solver.as_str(), "EXACT" | "FAST" | "MANIFOLD") {
        return Err(fallback(format!(
            "BOOLEAN solver '{solver}' is not supported"
        )));
    }
    if bool_prop(m, "use_self", false)? {
        return Err(fallback("BOOLEAN use_self is not supported"));
    }
    if bool_prop(m, "use_hole_tolerant", false)? {
        return Err(fallback("BOOLEAN use_hole_tolerant is not supported"));
    }
    let _ = float_prop(m, "double_threshold", 0.0)?;
    let _ = string_prop(m, "material_mode", "INDEX")?;
    let operation = string_prop(m, "operation", "DIFFERENCE")?.to_ascii_uppercase();
    let operation = match operation.as_str() {
        "DIFFERENCE" => "difference",
        "UNION" => "union",
        "INTERSECT" => "intersect",
        _ => {
            return Err(fallback(format!(
                "BOOLEAN operation '{operation}' is not supported"
            )));
        }
    };
    let operand_name = m
        .get("object")
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty())
        .ok_or_else(|| anyhow!("BOOLEAN modifier requires an object operand"))?;
    let operand_index = object_index(doc, operand_name)?;
    if operand_index == target_index {
        return Err(fallback(
            "BOOLEAN modifier cannot use the target object as its operand",
        ));
    }
    let target_world = doc.meshes[target_index].transform.matrix();
    ensure!(
        target_world.determinant().is_normal(),
        "BOOLEAN target transform is singular"
    );
    let operand_world = doc.meshes[operand_index].transform.matrix();
    ensure!(
        operand_world.determinant().is_normal(),
        "BOOLEAN operand transform is singular"
    );
    let to_local = target_world.inverse() * operand_world;
    ensure!(
        to_local.is_finite(),
        "BOOLEAN local operand transform is not finite"
    );
    let reflected = to_local.determinant() < 0.0;
    let mut local_positions =
        Vec::with_capacity(doc.meshes[operand_index].geometry.positions.len());
    for position in &doc.meshes[operand_index].geometry.positions {
        let point = to_local.transform_point3(Vec3::from_array(*position));
        ensure!(
            point.is_finite()
                && f64::from(point.x.abs()) <= MAX_COORD
                && f64::from(point.y.abs()) <= MAX_COORD
                && f64::from(point.z.abs()) <= MAX_COORD,
            "BOOLEAN operand exceeds supported bounds in target basis"
        );
        local_positions.push(point.to_array());
    }
    let mut local_indices = Vec::with_capacity(doc.meshes[operand_index].geometry.indices.len());
    for triangle in &doc.meshes[operand_index].geometry.indices {
        let mut triangle = *triangle;
        if reflected {
            triangle.swap(1, 2);
        }
        local_indices.push(triangle);
    }
    let operand_geometry = Geometry {
        positions: local_positions,
        indices: local_indices,
    };
    validate_input(&operand_geometry)?;
    let total_triangles = doc.meshes[target_index]
        .geometry
        .indices
        .len()
        .checked_add(operand_geometry.indices.len())
        .ok_or_else(|| anyhow!("BOOLEAN input triangle count overflow"))?;
    ensure!(
        total_triangles <= MAX_ELEMENTS,
        "BOOLEAN input exceeds the u32 index range"
    );
    let base = std::mem::take(&mut doc.meshes[target_index].geometry);
    let mut temp = Document::default();
    temp.meshes.push(Object {
        name: "__modifier_base".into(),
        transform: Transform::default(),
        geometry: base,
        material: None,
    });
    temp.meshes.push(Object {
        name: "__modifier_operand".into(),
        transform: Transform::default(),
        geometry: operand_geometry,
        material: None,
    });
    let params = serde_json::json!({
        "operation": operation,
        "base": "__modifier_base",
        "cutters": "__modifier_operand",
    });
    let result = boolean::boolean(&temp, &params);
    let original_base = temp.meshes.remove(0).geometry;
    match result {
        Ok(Some(geometry)) => {
            if let Err(error) = validate_output(&geometry) {
                doc.meshes[target_index].geometry = original_base;
                return Err(error);
            }
            doc.meshes[target_index].geometry = geometry;
            Ok(())
        }
        Ok(None) => {
            doc.meshes[target_index].geometry = Geometry::default();
            Ok(())
        }
        Err(error) => {
            doc.meshes[target_index].geometry = original_base;
            Err(error)
        }
    }
}

fn apply_plan(doc: &mut Document, index: usize, plan: Plan) -> Result<()> {
    let geometry = std::mem::take(&mut doc.meshes[index].geometry);
    let result = execute_plan(&geometry, plan);
    match result {
        Ok(output) => {
            doc.meshes[index].geometry = output;
            Ok(())
        }
        Err(error) => {
            doc.meshes[index].geometry = geometry;
            Err(error)
        }
    }
}

fn execute_plan(geometry: &Geometry, plan: Plan) -> Result<Geometry> {
    if geometry.positions.is_empty() || geometry.indices.is_empty() {
        return Ok(geometry.clone());
    }
    match plan {
        Plan::Triangulate => execute_triangulate(geometry),
        Plan::Modifier(modifier) => execute_modifier(geometry, &modifier),
    }
}

fn execute_triangulate(geometry: &Geometry) -> Result<Geometry> {
    let engine = Engine::auto();
    match run_triangulate(&engine, geometry) {
        Ok(output) => Ok(output),
        Err(error) if engine.is_gpu() => {
            run_triangulate(&Engine::cpu(), geometry).map_err(|_| error)
        }
        Err(error) => Err(error),
    }
}

fn run_triangulate(engine: &Engine, geometry: &Geometry) -> Result<Geometry> {
    let mesh = geometry_to_mesh(engine, geometry)?;
    let output = mesh_to_geometry(engine, &mesh)?;
    validate_output(&output)?;
    Ok(output)
}

fn execute_modifier(geometry: &Geometry, modifier: &Modifier) -> Result<Geometry> {
    let engine = Engine::auto();
    match run_modifier(&engine, geometry, modifier) {
        Ok(output) => Ok(output),
        Err(error) if engine.is_gpu() => {
            run_modifier(&Engine::cpu(), geometry, modifier).map_err(|_| error)
        }
        Err(error) => Err(error),
    }
}

fn run_modifier(engine: &Engine, geometry: &Geometry, modifier: &Modifier) -> Result<Geometry> {
    // Connectivity is always planned on the host first; evaluate_stack moves
    // the numeric streams to the selected backend only when required.
    let mesh = geometry_to_mesh(&Engine::cpu(), geometry)?;
    let output = evaluate_stack(engine, &mesh, std::slice::from_ref(modifier))?;
    let output = mesh_to_geometry(engine, &output)?;
    validate_output(&output)?;
    Ok(output)
}

fn geometry_to_mesh(engine: &Engine, geometry: &Geometry) -> Result<Mesh> {
    let vertices = geometry.positions.len();
    let triangles = geometry.indices.len();
    ensure!(
        vertices <= MAX_ELEMENTS,
        "modifier: mesh vertex count exceeds the u32 index range"
    );
    ensure!(
        triangles <= MAX_ELEMENTS,
        "modifier: mesh triangle count exceeds the u32 index range"
    );
    let mut positions = Vec::with_capacity(vertices);
    for position in &geometry.positions {
        let point = Vec3::from_array(*position);
        ensure!(point.is_finite(), "modifier: non-finite vertex coordinate");
        positions.push(point);
    }
    let mut topology = Topology::default();
    for triangle in &geometry.indices {
        ensure!(
            triangle.iter().all(|&vertex| (vertex as usize) < vertices),
            "modifier: triangle index out of range"
        );
        topology.push(triangle);
    }
    Mesh::new(engine, &positions, topology, &[])
}

fn mesh_to_geometry(engine: &Engine, mesh: &Mesh) -> Result<Geometry> {
    mesh.validate()?;
    let raw_positions = engine.download(&mesh.positions)?;
    let vertex_count = raw_positions.len();
    ensure!(
        vertex_count <= MAX_ELEMENTS,
        "modifier: output vertex count exceeds the u32 index range"
    );
    let mut positions = Vec::with_capacity(vertex_count);
    for position in &raw_positions {
        let point = [position.x, position.y, position.z];
        for coord in point {
            ensure!(
                coord.is_finite() && f64::from(coord).abs() <= MAX_COORD,
                "modifier: output coordinate exceeds supported bounds"
            );
        }
        positions.push(point);
    }
    let mut indices = Vec::new();
    for face in mesh.topology.faces() {
        ensure!(face.len() >= 3, "modifier: degenerate output face");
        for &vertex in face {
            ensure!(
                (vertex as usize) < vertex_count,
                "modifier: output face index out of range"
            );
        }
        let added = face.len() - 2;
        ensure!(
            indices
                .len()
                .checked_add(added)
                .is_some_and(|count| count <= MAX_ELEMENTS),
            "modifier: output triangle count exceeds the u32 index range"
        );
        for pair in face[1..].windows(2) {
            indices.push([face[0], pair[0], pair[1]]);
        }
    }
    Ok(Geometry { positions, indices })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn cube(size: f32) -> Geometry {
        let s = size * 0.5;
        Geometry {
            positions: vec![
                [-s, -s, -s],
                [s, -s, -s],
                [s, s, -s],
                [-s, s, -s],
                [-s, -s, s],
                [s, -s, s],
                [s, s, s],
                [-s, s, s],
            ],
            indices: vec![
                [0, 2, 1],
                [0, 3, 2],
                [0, 4, 7],
                [0, 7, 3],
                [1, 2, 6],
                [1, 6, 5],
                [3, 7, 6],
                [3, 6, 2],
                [4, 5, 6],
                [4, 6, 7],
                [0, 1, 5],
                [0, 5, 4],
            ],
        }
    }

    fn translated(mut geometry: Geometry, offset: [f32; 3]) -> Geometry {
        for position in &mut geometry.positions {
            position[0] += offset[0];
            position[1] += offset[1];
            position[2] += offset[2];
        }
        geometry
    }

    fn document(name: &str, transform: Transform, geometry: Geometry) -> Document {
        let mut doc = Document::default();
        doc.meshes.push(Object {
            name: name.into(),
            transform,
            geometry,
            material: None,
        });
        doc
    }

    fn bounds_of(geometry: &Geometry) -> Bounds {
        validate_input(geometry).expect("valid geometry")
    }

    fn volume(geometry: &Geometry) -> f64 {
        geometry
            .indices
            .iter()
            .map(|triangle| {
                let vertex = |index: u32| {
                    let p = geometry.positions[index as usize];
                    [p[0] as f64, p[1] as f64, p[2] as f64]
                };
                let (a, b, c) = (
                    vertex(triangle[0]),
                    vertex(triangle[1]),
                    vertex(triangle[2]),
                );
                (a[0] * (b[1] * c[2] - b[2] * c[1])
                    + a[1] * (b[2] * c[0] - b[0] * c[2])
                    + a[2] * (b[0] * c[1] - b[1] * c[0]))
                    / 6.0
            })
            .sum()
    }

    #[test]
    fn boolean_uses_target_local_basis_and_preserves_operands() -> Result<()> {
        let target_transform = Transform {
            location: [10.0, 0.0, 0.0],
            rotation: [0.0; 3],
            scale: [2.0, 1.0, 1.0],
        };
        let operand_transform = Transform {
            location: [11.0, 0.0, 0.0],
            rotation: [0.0; 3],
            scale: [2.0, 1.0, 1.0],
        };
        let mut doc = Document::default();
        doc.meshes.push(Object {
            name: "Base".into(),
            transform: target_transform.clone(),
            geometry: cube(2.0),
            material: None,
        });
        doc.meshes.push(Object {
            name: "Tool".into(),
            transform: operand_transform,
            geometry: cube(2.0),
            material: None,
        });
        let tool_before = doc.meshes[1].geometry.clone();
        apply(
            &mut doc,
            "Base",
            &json!({
                "type": "BOOLEAN",
                "name": "Cut",
                "object": "Tool",
                "operation": "DIFFERENCE",
            }),
        )?;
        let result = &doc.meshes[0].geometry;
        assert!((volume(result) - 2.0).abs() < 1e-4, "{}", volume(result));
        let bounds = bounds_of(result);
        assert!((bounds.min[0] - (-1.0)).abs() < 1e-4);
        assert!((bounds.max[0] - (-0.5)).abs() < 1e-4);
        assert!((bounds.min[1] + 1.0).abs() < 1e-4);
        assert!((bounds.max[2] - 1.0).abs() < 1e-4);
        assert_eq!(doc.meshes[0].transform.location, [10.0, 0.0, 0.0]);
        assert_eq!(doc.meshes[0].transform.scale, [2.0, 1.0, 1.0]);
        assert_eq!(doc.meshes[1].geometry.positions, tool_before.positions);
        assert_eq!(doc.meshes[1].geometry.indices, tool_before.indices);
        Ok(())
    }

    #[test]
    fn boolean_union_and_fallback_options() -> Result<()> {
        let mut doc = Document::default();
        doc.meshes.push(Object {
            name: "Base".into(),
            transform: Transform::default(),
            geometry: cube(2.0),
            material: None,
        });
        doc.meshes.push(Object {
            name: "Tool".into(),
            transform: Transform {
                location: [1.0, 0.0, 0.0],
                ..Default::default()
            },
            geometry: cube(2.0),
            material: None,
        });
        apply(
            &mut doc,
            "Base",
            &json!({"type": "BOOLEAN", "object": "Tool", "operation": "UNION"}),
        )?;
        assert!((volume(&doc.meshes[0].geometry) - 12.0).abs() < 1e-3);
        let error = apply(
            &mut doc,
            "Base",
            &json!({"type": "BOOLEAN", "object": "Tool", "use_self": true}),
        )
        .expect_err("self boolean must fall back");
        assert!(error.downcast_ref::<crate::FallbackRequired>().is_some());
        let error = apply(
            &mut doc,
            "Base",
            &json!({"type": "BOOLEAN", "object": "Tool", "operand_type": "COLLECTION"}),
        )
        .expect_err("collection boolean must fall back");
        assert!(error.downcast_ref::<crate::FallbackRequired>().is_some());
        Ok(())
    }

    #[test]
    fn subsurf_doubles_topology_and_preflights_levels() -> Result<()> {
        let mut doc = document("Cube", Transform::default(), cube(2.0));
        apply(&mut doc, "Cube", &json!({"type": "SUBSURF", "levels": 1}))?;
        let geometry = &doc.meshes[0].geometry;
        assert_eq!(geometry.positions.len(), 38);
        assert_eq!(geometry.indices.len(), 72);
        let bounds = bounds_of(geometry);
        assert!(bounds.min[0] >= -1.0001 && bounds.max[0] <= 1.0001);
        let before = geometry.clone();
        let error = apply(&mut doc, "Cube", &json!({"type": "SUBSURF", "levels": 20}))
            .expect_err("levels must be preflighted");
        assert!(!error.to_string().is_empty());
        assert_eq!(doc.meshes[0].geometry.positions, before.positions);
        assert_eq!(doc.meshes[0].geometry.indices, before.indices);
        Ok(())
    }

    #[test]
    fn mirror_copies_axes_and_merges_on_cpu_planner() -> Result<()> {
        let mut doc = document(
            "Part",
            Transform::default(),
            translated(cube(1.0), [1.0, 0.0, 0.0]),
        );
        apply(
            &mut doc,
            "Part",
            &json!({
                "type": "MIRROR",
                "use_axis": [true, false, false],
                "use_mirror_merge": true,
                "merge_threshold": 0.001,
            }),
        )?;
        let geometry = &doc.meshes[0].geometry;
        assert_eq!(geometry.positions.len(), 16);
        assert_eq!(geometry.indices.len(), 24);
        let bounds = bounds_of(geometry);
        assert!((bounds.min[0] - (-1.5)).abs() < 1e-5);
        assert!((bounds.max[0] - 1.5).abs() < 1e-5);
        let error = apply(
            &mut doc,
            "Part",
            &json!({
                "type": "MIRROR",
                "use_axis": [true, false, false],
                "use_bisect_flip_axis": [true, false, false],
            }),
        )
        .expect_err("bisect flip must fall back");
        assert!(error.downcast_ref::<crate::FallbackRequired>().is_some());
        Ok(())
    }

    #[test]
    fn array_copies_and_preflights_large_counts() -> Result<()> {
        let mut doc = document("Cube", Transform::default(), cube(1.0));
        apply(
            &mut doc,
            "Cube",
            &json!({
                "type": "ARRAY",
                "count": 3,
                "use_relative_offset": true,
                "relative_offset_displace": [1.0, 0.0, 0.0],
            }),
        )?;
        let geometry = &doc.meshes[0].geometry;
        assert_eq!(geometry.positions.len(), 24);
        assert_eq!(geometry.indices.len(), 36);
        let bounds = bounds_of(geometry);
        assert!((bounds.min[0] - (-0.5)).abs() < 1e-5);
        assert!((bounds.max[0] - 2.5).abs() < 1e-5);
        let before = geometry.clone();
        let error = apply(
            &mut doc,
            "Cube",
            &json!({"type": "ARRAY", "count": u32::MAX}),
        )
        .expect_err("huge array must be preflighted");
        assert!(!error.to_string().is_empty());
        assert_eq!(doc.meshes[0].geometry.positions, before.positions);
        assert_eq!(doc.meshes[0].geometry.indices, before.indices);
        Ok(())
    }

    #[test]
    fn solidify_builds_closed_shell_and_rims() -> Result<()> {
        let mut doc = document("Cube", Transform::default(), cube(2.0));
        apply(
            &mut doc,
            "Cube",
            &json!({"type": "SOLIDIFY", "thickness": 0.1, "offset": -1.0}),
        )?;
        let geometry = &doc.meshes[0].geometry;
        assert_eq!(geometry.positions.len(), 16);
        assert_eq!(geometry.indices.len(), 24);
        let bounds = bounds_of(geometry);
        assert!(bounds.min[0] >= -1.0001 && bounds.max[0] <= 1.0001);

        let mut open = document(
            "Plane",
            Transform::default(),
            Geometry {
                positions: vec![
                    [-1.0, -1.0, 0.0],
                    [1.0, -1.0, 0.0],
                    [1.0, 1.0, 0.0],
                    [-1.0, 1.0, 0.0],
                ],
                indices: vec![[0, 1, 2], [0, 2, 3]],
            },
        );
        apply(
            &mut open,
            "Plane",
            &json!({"type": "SOLIDIFY", "thickness": 0.1, "use_rim": true}),
        )?;
        let geometry = &open.meshes[0].geometry;
        assert_eq!(geometry.positions.len(), 8);
        assert_eq!(geometry.indices.len(), 12);
        Ok(())
    }

    #[test]
    fn bevel_rounds_edges_and_exposes_vertices() -> Result<()> {
        let mut doc = document("Cube", Transform::default(), cube(2.0));
        apply(
            &mut doc,
            "Cube",
            &json!({
                "type": "BEVEL",
                "width": 0.1,
                "segments": 1,
                "limit_method": "NONE",
                "affect": "EDGES",
            }),
        )?;
        let geometry = &doc.meshes[0].geometry;
        assert!(geometry.indices.len() > 12);
        assert!(geometry.positions.len() > 8);
        assert!(volume(geometry).abs() > 1.0);
        let bounds = bounds_of(geometry);
        assert!(bounds.min[0] >= -1.5 && bounds.max[0] <= 1.5);
        Ok(())
    }

    #[test]
    fn displace_applies_local_texture_and_direction() -> Result<()> {
        let mut doc = document("Cube", Transform::default(), cube(1.25));
        let before = doc.meshes[0].geometry.positions.clone();
        apply(
            &mut doc,
            "Cube",
            &json!({
                "type": "DISPLACE",
                "strength": 0.25,
                "mid_level": 0.5,
                "direction": "X",
                "texture": {
                    "type": "CLOUDS",
                    "noise_scale": 1.0,
                    "noise_depth": 2,
                    "roughness": 0.5,
                },
            }),
        )?;
        let after = &doc.meshes[0].geometry.positions;
        assert_eq!(after.len(), before.len());
        assert_eq!(doc.meshes[0].geometry.indices.len(), 12);
        let mut changed = false;
        for (old, new) in before.iter().zip(after) {
            assert!((old[1] - new[1]).abs() < 1e-6);
            assert!((old[2] - new[2]).abs() < 1e-6);
            if (old[0] - new[0]).abs() > 1e-5 {
                changed = true;
            }
        }
        assert!(changed);

        let error = apply(
            &mut doc,
            "Cube",
            &json!({"type": "DISPLACE", "texture_type": "MUSGRAVE"}),
        )
        .expect_err("unknown texture must fall back");
        assert!(error.downcast_ref::<crate::FallbackRequired>().is_some());
        Ok(())
    }

    #[test]
    fn triangulate_keeps_triangles_and_unknown_types_fall_back() -> Result<()> {
        let mut doc = document("Cube", Transform::default(), cube(2.0));
        let before = doc.meshes[0].geometry.clone();
        apply(
            &mut doc,
            "Cube",
            &json!({"type": "TRIANGULATE", "quad_method": "BEAUTY"}),
        )?;
        let after = &doc.meshes[0].geometry;
        assert_eq!(after.positions.len(), before.positions.len());
        assert_eq!(after.indices.len(), before.indices.len());
        let error = apply(&mut doc, "Cube", &json!({"type": "SKIN"}))
            .expect_err("unported type must fall back");
        assert!(error.downcast_ref::<crate::FallbackRequired>().is_some());

        let error = apply(
            &mut doc,
            "Cube",
            &json!({"type": "SUBSURF", "unknown_prop": true}),
        )
        .expect_err("unknown property must fall back");
        assert!(error.downcast_ref::<crate::FallbackRequired>().is_some());
        Ok(())
    }

    #[test]
    fn bevel_segments_and_triangulate_min_vertices_accept_high_values() -> Result<()> {
        let mut doc = document("Cube", Transform::default(), cube(2.0));
        apply(
            &mut doc,
            "Cube",
            &json!({
                "type": "BEVEL",
                "width": 0.05,
                "segments": 65,
                "limit_method": "NONE",
                "affect": "EDGES",
            }),
        )?;
        assert!(doc.meshes[0].geometry.indices.len() > 12);
        let mut tri = document("TriCube", Transform::default(), cube(2.0));
        apply(
            &mut tri,
            "TriCube",
            &json!({"type": "TRIANGULATE", "min_vertices": 5000}),
        )?;
        assert_eq!(tri.meshes[0].geometry.indices.len(), 12);
        Ok(())
    }
}
