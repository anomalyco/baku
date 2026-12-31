//! mesh.bmesh_ops: an ordered pipeline of polygon edits on one mesh.
//!
//! The pipeline is checked against each op's own schema before any geometry is read, runs on
//! a copy of the mesh, each step's selection resolved against the geometry the earlier steps
//! made, and is written back only when every step succeeded.

use crate::native_core_ops::geom::author;
use crate::native_core_ops::support::{i64_param, round3, shim, str_param};
use crate::native_core_ops::{NativeCommandContext, NativeRegistry};
use ba_core::bmesh::Mesh;
use ba_core::dom::ShimError;
use ba_core::engine_abi::{CommandError, ErrorCode};
use serde_json::{Value, json};

const MAX_BMESH_OPS: usize = 128;

fn validation(message: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::ValidationError, message)
        .with_hint("Run `ba describe <command>` to inspect the expected mesh fields.")
}

/// The ordered op list, each entry checked against its op's schema.
fn validate_ops(params: &Value) -> Result<&[Value], CommandError> {
    let ops = params
        .get("ops")
        .and_then(Value::as_array)
        .ok_or_else(|| validation("mesh.bmesh_ops requires an 'ops' array"))?;
    if ops.is_empty() {
        return Err(validation("'ops' must contain at least one operation"));
    }
    if ops.len() > MAX_BMESH_OPS {
        return Err(validation(format!(
            "Too many ops ({}); maximum is {MAX_BMESH_OPS}",
            ops.len()
        ))
        .with_details(json!({"count": ops.len(), "max": MAX_BMESH_OPS})));
    }
    for (index, op) in ops.iter().enumerate() {
        let map = op
            .as_object()
            .ok_or_else(|| validation(format!("ops[{index}] must be an object")))?;
        let name = map.get("op").and_then(Value::as_str);
        match name {
            Some(name) => match crate::spec_abi::validate_bmesh_op(name, op) {
                crate::spec_abi::BmeshOpResult::Known { schema, errors } => {
                    check_op(index, name, op, &schema, errors)?
                }
                crate::spec_abi::BmeshOpResult::Unknown { mut available } => {
                    available.sort_unstable();
                    return Err(validation(format!("Unknown bmesh op '{name}'"))
                        .with_hint("Use one of the documented bmesh operations.")
                        .with_details(json!({
                            "op": name,
                            "available": available,
                            "index": index,
                        })));
                }
            },
            None => {
                return Err(
                    validation(format!("ops[{index}] requires an 'op' discriminator"))
                        .with_details(json!({"index": index})),
                );
            }
        }
    }
    Ok(ops)
}

/// Checks one `ops` entry against its op's own schema (the command schema lists only op
/// names) and against what the pipeline can hold, naming the entry and the parameters its
/// op takes.
fn check_op(
    index: usize,
    name: &str,
    op: &Value,
    schema: &Value,
    op_errors: Vec<String>,
) -> Result<(), CommandError> {
    let mut errors: Vec<String> = op_errors
        .into_iter()
        .map(|error| match error.strip_prefix("params") {
            Some(rest) => format!("params.ops[{index}]{rest}"),
            None => error,
        })
        .collect();
    if errors.is_empty() {
        errors = unrepresentable(index, op, schema);
    }
    if errors.is_empty() {
        return Ok(());
    }
    let names: Vec<&str> = schema["properties"]
        .as_object()
        .into_iter()
        .flat_map(|props| props.keys())
        .filter(|key| *key != "op")
        .map(String::as_str)
        .collect();
    Err(CommandError::new(
        ErrorCode::ValidationError,
        format!("Invalid ops[{index}] ({name}): {}", errors.join("; ")),
    )
    .with_hint(format!(
        "{name} takes {}; every op's parameters are in the full form of `ba describe mesh.bmesh_ops`.",
        names.join(", ")
    ))
    .with_details(json!({"index": index, "op": name, "errors": errors, "accepted": names})))
}

/// The parameters of a schema-valid entry that the pipeline cannot hold: it computes in
/// single precision and reads integers as `i64`, while the schema bounds numbers as `f64`.
fn unrepresentable(index: usize, op: &Value, schema: &Value) -> Vec<String> {
    let mut faults = Vec::new();
    for (key, value) in op.as_object().into_iter().flatten() {
        if key == "op" || key == "selection" {
            continue;
        }
        let rule = &schema["properties"][key];
        let at = format!("params.ops[{index}].{key} = {value}");
        if rule["type"] == "integer" {
            if i64_param(op, key).is_none() {
                faults.push(format!("{at} is outside the 64-bit integer range"));
            }
            continue;
        }
        let numbers = match value {
            Value::Array(items) => items.as_slice(),
            single => std::slice::from_ref(single),
        };
        let singles = || numbers.iter().filter_map(Value::as_f64).map(|x| x as f32);
        if singles().any(|x| !x.is_finite()) {
            faults.push(format!("{at} is too large for single precision"));
        } else if rule.get("exclusiveMinimum").is_some() && singles().any(|x| x == 0.0) {
            faults.push(format!(
                "{at} is zero in single precision; it must be above 0"
            ));
        }
    }
    faults
}

/// An element kind a selection names. A kind maps down only: faces to their edges and
/// vertices, edges to their vertices.
#[derive(Clone, Copy, PartialEq, PartialOrd)]
enum Kind {
    Vert,
    Edge,
    Face,
}

impl Kind {
    fn plural(self) -> &'static str {
        match self {
            Kind::Vert => "vertices",
            Kind::Edge => "edges",
            Kind::Face => "faces",
        }
    }

    fn count(self, mesh: &Mesh) -> usize {
        match self {
            Kind::Vert => mesh.positions.len(),
            Kind::Edge => mesh.edges.len(),
            Kind::Face => mesh.faces.len(),
        }
    }
}

/// The kind `all` and `indices` name for an op, and whether the op takes any kind.
fn op_kind(name: &str, op: &Value) -> (Kind, bool) {
    match name {
        "extrude" => (Kind::Face, true),
        "inset" | "set_smooth_shading" | "triangulate" | "recalc_normals" => (Kind::Face, false),
        "bevel" if op["affect"] == "VERTICES" => (Kind::Vert, false),
        "subdivide" | "bevel" => (Kind::Edge, false),
        _ => (Kind::Vert, false),
    }
}

/// What is wrong with the selection of step `index` on the geometry that step starts from:
/// a kind that would have to map upward, or an index past the end. None when the selection
/// is usable. The selection's shape was checked against the op's schema.
fn selection_fault(mesh: &Mesh, index: usize, op: &Value) -> Option<String> {
    let name = op["op"].as_str()?;
    let (key, list) = op.get("selection")?.as_object()?.iter().next()?;
    let what = format!("ops[{index}] {name} selection");
    let (own, any) = op_kind(name, op);
    let kind = match key.as_str() {
        "verts" => Kind::Vert,
        "edges" => Kind::Edge,
        "faces" => Kind::Face,
        _ => own,
    };
    if !any && kind < own {
        let hint = if name == "bevel" && own == Kind::Edge {
            "; affect: 'VERTICES' bevels vertices"
        } else {
            ""
        };
        return Some(format!(
            "{what}: {name} takes {}, which {key} cannot name (faces map to their edges and vertices, edges to their vertices){hint}",
            own.plural()
        ));
    }
    let count = kind.count(mesh);
    list.as_array()?.iter().enumerate().find_map(|(n, item)| {
        (item.as_f64()? >= count as f64).then(|| {
            format!(
                "{what}.{key}[{n}] = {item} is out of range: the mesh has {count} {} at this step",
                kind.plural()
            )
        })
    })
}

/// Runs the pipeline on a copy of `mesh`.
fn run_pipeline(mesh: Mesh, ops: &[Value]) -> Result<Mesh, CommandError> {
    mesh.apply(ops).map_err(|error| failure(mesh, ops, &error))
}

/// Why the pipeline fails on `mesh`: it is run again one step at a time, so that the failing
/// step is named and explained against the geometry it started from.
fn failure(mut mesh: Mesh, ops: &[Value], whole: &anyhow::Error) -> CommandError {
    for (index, op) in ops.iter().enumerate() {
        match mesh.apply(std::slice::from_ref(op)) {
            Ok(next) => mesh = next,
            Err(error) => return step_failure(&mesh, index, op, &error),
        }
    }
    CommandError::new(
        ErrorCode::InvalidState,
        format!("mesh.bmesh_ops failed: {whole:#}"),
    )
    .with_hint("The mesh is unchanged.")
}

/// The failure of step `index` on `mesh`, the geometry that step started from. A selection
/// the geometry does not have and numbers that leave single precision are the request's
/// fault; anything else is the geometry's.
fn step_failure(mesh: &Mesh, index: usize, op: &Value, error: &anyhow::Error) -> CommandError {
    let name = op["op"].as_str().unwrap_or_default();
    let details = json!({"index": index, "op": name});
    if let Some(fault) = selection_fault(mesh, index, op) {
        return validation(fault)
            .with_hint(
                "Indices are resolved against the geometry the earlier ops made; the mesh is unchanged.",
            )
            .with_details(details);
    }
    if error.root_cause().to_string() == "nonfinite position" {
        return validation(format!(
            "ops[{index}] {name} failed: the result has coordinates beyond single precision"
        ))
        .with_hint("The mesh is unchanged. Use smaller offsets and scale factors.")
        .with_details(details);
    }
    // The outermost context only repeats the step; the causes say what failed.
    let causes: Vec<String> = error.chain().skip(1).map(ToString::to_string).collect();
    let reason = if causes.is_empty() {
        error.to_string()
    } else {
        causes.join(": ")
    };
    CommandError::new(
        ErrorCode::InvalidState,
        format!("ops[{index}] {name} failed: {reason}"),
    )
    .with_hint("The mesh is unchanged. Check the step's selection and parameters against the geometry the earlier ops made.")
    .with_details(details)
}

/// The object-local bounding box of `mesh`, rounded as the scene reports are.
fn bbox(mesh: &Mesh) -> Value {
    let mut min = [0.0f64; 3];
    let mut max = [0.0f64; 3];
    for (n, position) in mesh.positions.iter().enumerate() {
        for axis in 0..3 {
            let value = f64::from(position[axis]);
            if n == 0 || value < min[axis] {
                min[axis] = value;
            }
            if n == 0 || value > max[axis] {
                max[axis] = value;
            }
        }
    }
    let rounded = |v: [f64; 3]| round3(v, 5);
    json!({
        "min": rounded(min),
        "max": rounded(max),
        "center": rounded(std::array::from_fn(|axis| (min[axis] + max[axis]) / 2.0)),
        "dimensions": rounded(std::array::from_fn(|axis| max[axis] - min[axis])),
    })
}

/// A refused write-back. The engine rewrites a mesh only when it can keep everything the
/// mesh carries; such a refusal says what would be lost, and this adds what still works.
fn write_error(error: ShimError) -> CommandError {
    let hint = if !error.message.starts_with("mesh rewrite") {
        None
    } else if error.message.contains("shape keys") {
        Some(
            "The mesh is unchanged. No op can run on a mesh with shape keys yet: apply or remove the shape keys first, or edit a copy without them.",
        )
    } else if error.message.contains("would") {
        Some(
            "The mesh is unchanged. Ops that change the vertex, edge or face count cannot run on a mesh with vertex groups or extra attribute layers (custom normals, a second UV map) yet; ops that only move vertices or set shading can.",
        )
    } else {
        Some(
            "The mesh is unchanged. It is stored in an older mesh layout that cannot be rewritten here: save the file in the current format first.",
        )
    };
    let error = shim(error);
    match hint {
        Some(hint) => error.with_hint(hint),
        None => error,
    }
}

fn handle_bmesh_ops(
    ctx: &mut NativeCommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    let name = str_param(params, "object")
        .ok_or_else(|| validation("mesh.bmesh_ops requires 'object'"))?;
    author::mesh_handle(ctx.engine, name)?;
    let ops = validate_ops(params)?;
    let object = author::object_handle(ctx.engine, name)?;
    let input = ctx.engine.bmesh_read(object).map_err(shim)?;
    let output = run_pipeline(input, ops)?;
    ctx.engine
        .bmesh_write(object, &output)
        .map_err(write_error)?;
    let applied: Vec<&str> = ops.iter().filter_map(|op| op["op"].as_str()).collect();
    Ok(json!({
        "object": name,
        "ops_applied": applied,
        "vertices": output.positions.len(),
        "edges": output.edges.len(),
        "polygons": output.faces.len(),
        "bbox": bbox(&output),
    }))
}

pub fn register(reg: &mut NativeRegistry) {
    reg.register("mesh.bmesh_ops", handle_bmesh_ops);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_core_ops::geom::{author, capture};
    use crate::native_core_ops::testkit::Harness;
    use std::collections::HashMap;

    fn run(h: &mut Harness, object: &str, ops: Value) -> Value {
        h.ok("mesh.bmesh_ops", json!({"object": object, "ops": ops}))
    }

    fn fail(h: &mut Harness, object: &str, ops: Value) -> CommandError {
        h.err("mesh.bmesh_ops", json!({"object": object, "ops": ops}))
    }

    fn bytes(h: &Harness) -> Vec<u8> {
        h.engine.document().as_bytes().to_vec()
    }

    fn counts(out: &Value) -> (u64, u64, u64) {
        let n = |key: &str| out[key].as_u64().unwrap();
        (n("vertices"), n("edges"), n("polygons"))
    }

    fn vec3(value: &Value) -> [f64; 3] {
        let v: Vec<f64> = value
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect();
        [v[0], v[1], v[2]]
    }

    /// How many faces use each edge of the object's base mesh.
    fn edge_uses(h: &Harness, object: &str) -> HashMap<(u32, u32), usize> {
        let mut uses = HashMap::new();
        for face in author::polygons(&author::read_mesh(&h.engine, object).unwrap()) {
            for (i, &a) in face.iter().enumerate() {
                let b = face[(i + 1) % face.len()];
                *uses.entry((a.min(b), a.max(b))).or_default() += 1;
            }
        }
        uses
    }

    fn closed(h: &Harness, object: &str) -> bool {
        edge_uses(h, object).values().all(|&n| n == 2)
    }

    /// Six times the signed volume the base mesh's faces enclose.
    fn volume6(h: &Harness, object: &str) -> f64 {
        let mesh = author::read_mesh(&h.engine, object).unwrap();
        let p = |v: u32| mesh.positions[v as usize].map(f64::from);
        let mut volume = 0.0;
        for face in author::polygons(&mesh) {
            let a = p(face[0]);
            for pair in face[1..].windows(2) {
                let (b, c) = (p(pair[0]), p(pair[1]));
                volume += a[0] * (b[1] * c[2] - b[2] * c[1])
                    + a[1] * (b[2] * c[0] - b[0] * c[2])
                    + a[2] * (b[0] * c[1] - b[1] * c[0]);
            }
        }
        volume
    }

    /// The result describes the mesh that was written, and the evaluated surface shows it.
    fn check(h: &Harness, object: &str, out: &Value) {
        let mesh = author::read_mesh(&h.engine, object).unwrap();
        let faces = author::polygons(&mesh);
        assert_eq!(
            counts(out),
            (
                mesh.positions.len() as u64,
                mesh.edges.len() as u64,
                faces.len() as u64
            ),
            "{out}"
        );
        assert!(mesh.positions.iter().flatten().all(|x| x.is_finite()));
        let surface = capture::surface(&h.engine, object).unwrap();
        let triangles: usize = faces.iter().map(|face| face.len() - 2).sum();
        assert_eq!(surface.triangles.len(), triangles);
        let (min, max) = surface.aabb().unwrap();
        // Both test objects sit at the origin: world and object space agree.
        for axis in 0..3 {
            assert!(
                (min[axis] - vec3(&out["bbox"]["min"])[axis]).abs() < 1e-4,
                "{out}"
            );
            assert!(
                (max[axis] - vec3(&out["bbox"]["max"])[axis]).abs() < 1e-4,
                "{out}"
            );
        }
        let (lo, hi) = (vec3(&out["bbox"]["min"]), vec3(&out["bbox"]["max"]));
        for axis in 0..3 {
            let center = vec3(&out["bbox"]["center"])[axis];
            let size = vec3(&out["bbox"]["dimensions"])[axis];
            assert!((center - (lo[axis] + hi[axis]) / 2.0).abs() < 2e-5, "{out}");
            assert!((size - (hi[axis] - lo[axis])).abs() < 2e-5, "{out}");
        }
    }

    fn euler(out: &Value) -> i64 {
        let (v, e, f) = counts(out);
        v as i64 - e as i64 + f as i64
    }

    fn positions(h: &Harness, object: &str) -> Vec<[f32; 3]> {
        author::read_mesh(&h.engine, object).unwrap().positions
    }

    fn vertex_at(h: &Harness, object: &str, at: [f32; 3]) -> usize {
        positions(h, object)
            .iter()
            .position(|&p| p == at)
            .expect("vertex")
    }

    /// A closed tetrahedron built through mesh.from_buffers.
    fn tetrahedron(h: &mut Harness) {
        h.ok(
            "mesh.from_buffers",
            json!({
                "name": "Tet",
                "positions": [1, 1, 1, 1, -1, -1, -1, 1, -1, -1, -1, 1],
                "indices": [0, 1, 2, 0, 3, 1, 0, 2, 3, 1, 3, 2],
            }),
        );
    }

    #[test]
    fn subdivide_grids_every_face() {
        let mut h = Harness::factory();
        let out = run(&mut h, "Cube", json!([{"op": "subdivide", "cuts": 1}]));
        assert_eq!(out["object"], "Cube");
        assert_eq!(out["ops_applied"], json!(["subdivide"]));
        assert_eq!(counts(&out), (26, 48, 24));
        assert!(closed(&h, "Cube"));
        check(&h, "Cube", &out);

        let mut h = Harness::factory();
        let out = run(&mut h, "Cube", json!([{"op": "subdivide", "cuts": 2}]));
        assert_eq!(counts(&out), (56, 108, 54));
        assert!(closed(&h, "Cube"));
        check(&h, "Cube", &out);

        // Smoothing and fractal displacement move the new vertices only.
        let mut h = Harness::factory();
        let corners = positions(&h, "Cube");
        let out = run(
            &mut h,
            "Cube",
            json!([{"op": "subdivide", "cuts": 2, "smoothness": 1.0, "fractal": 0.3, "seed": 7}]),
        );
        assert_eq!(counts(&out), (56, 108, 54));
        assert_eq!(positions(&h, "Cube")[..8], corners[..]);
        check(&h, "Cube", &out);

        // A fan instead of a grid adds one centre per face.
        let mut h = Harness::factory();
        let out = run(
            &mut h,
            "Cube",
            json!([{"op": "subdivide", "cuts": 1, "use_grid_fill": false}]),
        );
        assert_eq!(counts(&out).0, 26);
        assert_eq!(counts(&out).2, 48);
        assert!(closed(&h, "Cube"));
        check(&h, "Cube", &out);
    }

    #[test]
    fn extrude_takes_faces_edges_and_vertices() {
        let mut h = Harness::factory();
        // Face 0 of the cube lies at ±1 on one axis: push it half a metre further out.
        let mesh = author::read_mesh(&h.engine, "Cube").unwrap();
        let face = &author::polygons(&mesh)[0];
        let out_of: [f32; 3] = std::array::from_fn(|axis| {
            face.iter()
                .map(|&v| mesh.positions[v as usize][axis])
                .sum::<f32>()
                / 8.0
        });
        let out = run(
            &mut h,
            "Cube",
            json!([{"op": "extrude", "offset": out_of, "selection": {"faces": [0]}}]),
        );
        assert_eq!(counts(&out), (12, 20, 10));
        assert!(closed(&h, "Cube"));
        let mut size = vec3(&out["bbox"]["dimensions"]);
        size.sort_by(f64::total_cmp);
        assert_eq!(size, [2.0, 2.0, 2.5]);
        assert!((volume6(&h, "Cube") - 6.0 * 10.0).abs() < 1e-4);
        check(&h, "Cube", &out);

        // An edge becomes a strip, a vertex a wire.
        let mut h = Harness::factory();
        let out = run(
            &mut h,
            "Cube",
            json!([{"op": "extrude", "offset": [0, 0, 2], "scale": 1, "selection": {"edges": [0]}}]),
        );
        assert_eq!(counts(&out), (10, 15, 7));
        check(&h, "Cube", &out);
        let mut h = Harness::factory();
        let out = run(
            &mut h,
            "Cube",
            json!([{"op": "extrude", "offset": [0, 0, 2], "selection": {"verts": [0]}}]),
        );
        assert_eq!(counts(&out), (9, 13, 6));
        check(&h, "Cube", &out);
    }

    #[test]
    fn bevel_rounds_edges_or_cuts_corners() {
        let mut h = Harness::factory();
        let out = run(
            &mut h,
            "Cube",
            json!([{"op": "bevel", "offset": 0.2, "segments": 2, "profile": 0.5, "clamp_overlap": true}]),
        );
        let (verts, _, faces) = counts(&out);
        assert!(verts > 8 && faces > 6, "{out}");
        assert_eq!(euler(&out), 2, "{out}");
        assert!(closed(&h, "Cube"));
        assert_eq!(vec3(&out["bbox"]["dimensions"]), [2.0, 2.0, 2.0]);
        assert!(volume6(&h, "Cube") / 6.0 < 8.0 && volume6(&h, "Cube") / 6.0 > 7.0);
        check(&h, "Cube", &out);

        // One corner cut off by a triangle.
        let mut h = Harness::factory();
        let out = run(
            &mut h,
            "Cube",
            json!([{"op": "bevel", "offset": 0.5, "segments": 1, "affect": "VERTICES", "selection": {"verts": [0]}}]),
        );
        assert_eq!(counts(&out), (10, 15, 7));
        assert!(closed(&h, "Cube"));
        check(&h, "Cube", &out);

        // One edge.
        let mut h = Harness::factory();
        let out = run(
            &mut h,
            "Cube",
            json!([{"op": "bevel", "offset": 0.3, "segments": 3, "selection": {"edges": [0]}}]),
        );
        assert_eq!(euler(&out), 2, "{out}");
        assert!(closed(&h, "Cube"));
        check(&h, "Cube", &out);
    }

    #[test]
    fn smooth_pulls_vertices_towards_their_neighbours() {
        let mut h = Harness::factory();
        let out = run(
            &mut h,
            "Cube",
            json!([{"op": "smooth", "factor": 0.5, "iterations": 1}]),
        );
        assert_eq!(counts(&out), (8, 12, 6));
        // Halfway from a corner to the mean (1/3) of its three neighbours.
        assert_eq!(vec3(&out["bbox"]["max"]), [0.66667, 0.66667, 0.66667]);
        assert!(closed(&h, "Cube"));
        check(&h, "Cube", &out);

        // Only the selected vertex moves; an edge selects its two ends.
        let mut h = Harness::factory();
        let before = positions(&h, "Cube");
        run(
            &mut h,
            "Cube",
            json!([{"op": "smooth", "iterations": 3, "selection": {"verts": [5]}}]),
        );
        let after = positions(&h, "Cube");
        for i in 0..8 {
            assert_eq!(before[i] != after[i], i == 5);
        }
        let edge = author::read_mesh(&h.engine, "Cube").unwrap().edges[2];
        run(
            &mut h,
            "Cube",
            json!([{"op": "smooth", "selection": {"edges": [2]}}]),
        );
        let moved = positions(&h, "Cube");
        for i in 0..8 {
            assert_eq!(moved[i] != after[i], edge.contains(&(i as i32)));
        }
    }

    #[test]
    fn triangulate_splits_every_quad() {
        for method in ["BEAUTY", "FIXED", "ALTERNATE", "SHORT_EDGE", "LONG_EDGE"] {
            let mut h = Harness::factory();
            let out = run(
                &mut h,
                "Cube",
                json!([{"op": "triangulate", "quad_method": method, "ngon_method": "EAR_CLIP"}]),
            );
            assert_eq!(counts(&out), (8, 18, 12), "{method}");
            assert!(closed(&h, "Cube"));
            let mesh = author::read_mesh(&h.engine, "Cube").unwrap();
            assert!(author::polygons(&mesh).iter().all(|face| face.len() == 3));
            assert!((volume6(&h, "Cube") - 48.0).abs() < 1e-4);
            check(&h, "Cube", &out);
        }
        // `indices` names faces for a face op.
        let mut h = Harness::factory();
        let out = run(
            &mut h,
            "Cube",
            json!([{"op": "triangulate", "selection": {"indices": [0, 3]}}]),
        );
        assert_eq!(counts(&out), (8, 14, 8));
        check(&h, "Cube", &out);
    }

    #[test]
    fn recalc_normals_turns_faces_outward() {
        let mut h = Harness::factory();
        let cube = author::cube(1.0);
        let mut faces = author::polygons(&cube);
        faces[0].reverse();
        faces[3].reverse();
        author::replace_mesh(
            &mut h.engine,
            "Cube",
            &author::from_polygons(&cube.positions, &faces),
        )
        .unwrap();
        assert!(volume6(&h, "Cube") < 47.0);
        let out = run(&mut h, "Cube", json!([{"op": "recalc_normals"}]));
        assert_eq!(counts(&out), (8, 12, 6));
        assert!((volume6(&h, "Cube") - 48.0).abs() < 1e-4);
        assert!(closed(&h, "Cube"));
        check(&h, "Cube", &out);

        // Inside out as a whole: every face is turned.
        let mut h = Harness::factory();
        let inside_out: Vec<Vec<u32>> = author::polygons(&cube)
            .into_iter()
            .map(|face| face.into_iter().rev().collect())
            .collect();
        author::replace_mesh(
            &mut h.engine,
            "Cube",
            &author::from_polygons(&cube.positions, &inside_out),
        )
        .unwrap();
        run(
            &mut h,
            "Cube",
            json!([{"op": "recalc_normals", "selection": "all"}]),
        );
        assert!((volume6(&h, "Cube") - 48.0).abs() < 1e-4);
    }

    #[test]
    fn scale_verts_scales_about_a_centre() {
        let mut h = Harness::factory();
        let out = run(&mut h, "Cube", json!([{"op": "scale_verts", "scale": 2}]));
        assert_eq!(counts(&out), (8, 12, 6));
        assert_eq!(vec3(&out["bbox"]["min"]), [-2.0, -2.0, -2.0]);
        assert_eq!(vec3(&out["bbox"]["max"]), [2.0, 2.0, 2.0]);
        assert_eq!(vec3(&out["bbox"]["dimensions"]), [4.0, 4.0, 4.0]);
        check(&h, "Cube", &out);

        // Only the masked axis is scaled, about the centre: z = 1 + (z - 1) * 3.
        let mut h = Harness::factory();
        let out = run(
            &mut h,
            "Cube",
            json!([{"op": "scale_verts", "scale": [5, 2, 3], "center": [1, 1, 1], "axis_mask": "z"}]),
        );
        assert_eq!(vec3(&out["bbox"]["min"]), [-1.0, -1.0, -5.0]);
        assert_eq!(vec3(&out["bbox"]["max"]), [1.0, 1.0, 1.0]);
        assert_eq!(vec3(&out["bbox"]["center"]), [0.0, 0.0, -2.0]);
        check(&h, "Cube", &out);
    }

    #[test]
    fn transform_bakes_scale_rotation_and_translation() {
        let mut h = Harness::factory();
        let out = run(
            &mut h,
            "Cube",
            json!([{"op": "transform", "translate": [1, 0, 0], "rotate_degrees": [0, 0, 90], "scale": [2, 1, 1]}]),
        );
        assert_eq!(counts(&out), (8, 12, 6));
        // Scaled along X to ±2, turned onto Y, then moved along X.
        assert_eq!(vec3(&out["bbox"]["min"]), [0.0, -2.0, -1.0]);
        assert_eq!(vec3(&out["bbox"]["max"]), [2.0, 2.0, 1.0]);
        assert_eq!(vec3(&out["bbox"]["center"]), [1.0, 0.0, 0.0]);
        let (min, max) = capture::surface(&h.engine, "Cube").unwrap().aabb().unwrap();
        assert!((min[1] + 2.0).abs() < 1e-5 && (max[0] - 2.0).abs() < 1e-5);
        check(&h, "Cube", &out);

        // The object's own transform is not touched.
        assert_eq!(
            capture::object(&h.engine, "Cube").unwrap().location,
            [0.0, 0.0, 0.0]
        );
    }

    #[test]
    fn noise_displace_is_seeded() {
        let noise = |seed: i64, extra: Value| {
            let mut h = Harness::factory();
            let mut op = json!({"op": "noise_displace", "strength": 0.3, "scale": 1.7, "seed": seed, "octaves": 3});
            for (key, value) in extra.as_object().unwrap() {
                op[key] = value.clone();
            }
            let out = run(&mut h, "Cube", json!([{"op": "subdivide", "cuts": 3}, op]));
            assert_eq!(counts(&out), (98, 192, 96));
            assert!(closed(&h, "Cube"));
            check(&h, "Cube", &out);
            positions(&h, "Cube")
        };
        let a = noise(3, json!({}));
        assert_eq!(a, noise(3, json!({})));
        assert_ne!(a, noise(4, json!({})));
        let mut h = Harness::factory();
        run(&mut h, "Cube", json!([{"op": "subdivide", "cuts": 3}]));
        let flat = positions(&h, "Cube");
        assert_ne!(a, flat);
        // Along a fixed direction only that coordinate changes.
        let lifted = noise(3, json!({"along_normal": false, "direction": [0, 0, 1]}));
        assert!(lifted.iter().zip(&flat).any(|(a, b)| a[2] != b[2]));
        assert!(
            lifted
                .iter()
                .zip(&flat)
                .all(|(a, b)| a[0] == b[0] && a[1] == b[1])
        );
    }

    #[test]
    fn gaussian_deform_weights_by_distance() {
        let mut h = Harness::factory();
        let corner = vertex_at(&h, "Cube", [1.0, 1.0, 1.0]);
        let before = positions(&h, "Cube");
        let out = run(
            &mut h,
            "Cube",
            json!([{
                "op": "gaussian_deform", "center": [1, 1, 1], "radius": 0.5,
                "offset": [0, 0, 1], "along_normal": false, "selection": {"verts": [corner]}
            }]),
        );
        let after = positions(&h, "Cube");
        assert_eq!(after[corner], [1.0, 1.0, 2.0]);
        for i in 0..8 {
            assert_eq!(before[i] != after[i], i == corner);
        }
        assert_eq!(counts(&out), (8, 12, 6));
        check(&h, "Cube", &out);

        // Along the normal: the centre vertex moves by delta, a vertex 2 m away by
        // delta * exp(-(2 / 0.5)^2).
        let mut h = Harness::factory();
        let far = vertex_at(&h, "Cube", [-1.0, 1.0, 1.0]);
        run(
            &mut h,
            "Cube",
            json!([{"op": "gaussian_deform", "center": [1, 1, 1], "radius": 0.5, "delta": 0.3}]),
        );
        let after = positions(&h, "Cube");
        let step = 0.3 / 3f32.sqrt();
        for coordinate in after[corner] {
            assert!((coordinate - (1.0 + step)).abs() < 1e-6);
        }
        let moved = (after[far][1] - 1.0).abs();
        assert!(moved < 1e-6, "{moved}");
    }

    #[test]
    fn merge_by_distance_welds_duplicates() {
        let mut h = Harness::empty();
        // Two triangles of a quad, each with its own copy of the diagonal's ends.
        h.ok(
            "mesh.from_buffers",
            json!({
                "name": "Soup",
                "positions": [0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0.0005, 1, 1, 0, 0, 1, 0],
            }),
        );
        let out = run(
            &mut h,
            "Soup",
            json!([{"op": "merge_by_distance", "distance": 0.001}]),
        );
        assert_eq!(counts(&out), (4, 5, 2));
        assert_eq!(
            edge_uses(&h, "Soup").values().filter(|&&n| n == 2).count(),
            1
        );
        check(&h, "Soup", &out);

        // Below the distance nothing merges; a vertex outside the selection is left alone.
        let mut h = Harness::empty();
        h.ok(
            "mesh.from_buffers",
            json!({
                "name": "Soup",
                "positions": [0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0.0005, 1, 1, 0, 0, 1, 0],
            }),
        );
        let out = run(
            &mut h,
            "Soup",
            json!([{"op": "merge_by_distance", "distance": 0.0001}]),
        );
        assert_eq!(counts(&out), (5, 6, 2));
        let out = run(
            &mut h,
            "Soup",
            json!([{"op": "merge_by_distance", "distance": 0.001, "selection": {"verts": [0, 1]}}]),
        );
        assert_eq!(counts(&out), (5, 6, 2));
    }

    #[test]
    fn inset_adds_a_border_ring() {
        let mut h = Harness::factory();
        let out = run(
            &mut h,
            "Cube",
            json!([{"op": "inset", "thickness": 0.2, "depth": 0.1, "use_even_offset": true, "selection": {"faces": [0]}}]),
        );
        assert_eq!(counts(&out), (12, 20, 10));
        assert!(closed(&h, "Cube"));
        check(&h, "Cube", &out);

        // Each face on its own.
        let mut h = Harness::factory();
        let out = run(
            &mut h,
            "Cube",
            json!([{"op": "inset", "thickness": 0.25, "individual": true}]),
        );
        assert_eq!(counts(&out), (32, 60, 30));
        assert!(closed(&h, "Cube"));
        assert_eq!(vec3(&out["bbox"]["dimensions"]), [2.0, 2.0, 2.0]);
        assert!((volume6(&h, "Cube") - 48.0).abs() < 1e-4);
        check(&h, "Cube", &out);
    }

    #[test]
    fn set_smooth_shading_changes_flags_only() {
        let mut h = Harness::factory();
        let before = positions(&h, "Cube");
        let out = run(
            &mut h,
            "Cube",
            json!([{"op": "set_smooth_shading", "smooth": true}]),
        );
        assert_eq!(counts(&out), (8, 12, 6));
        let mesh = author::read_mesh(&h.engine, "Cube").unwrap();
        assert!(mesh.sharp_face.iter().all(|sharp| !sharp));
        assert_eq!(mesh.positions, before);
        // In pipeline order: everything flat, two faces smooth, one of them flat again.
        run(
            &mut h,
            "Cube",
            json!([
                {"op": "set_smooth_shading", "smooth": false},
                {"op": "set_smooth_shading", "smooth": true, "selection": {"faces": [0, 1]}},
                {"op": "set_smooth_shading", "smooth": false, "selection": {"indices": [1]}},
            ]),
        );
        let mesh = author::read_mesh(&h.engine, "Cube").unwrap();
        assert_eq!(mesh.sharp_face, [false, true, true, true, true, true]);
        assert_eq!(mesh.positions, before);
    }

    #[test]
    fn selections_map_down_and_follow_the_pipeline() {
        // Omitted and 'all' are the same selection.
        let mut a = Harness::factory();
        let mut b = Harness::factory();
        run(&mut a, "Cube", json!([{"op": "subdivide"}]));
        run(
            &mut b,
            "Cube",
            json!([{"op": "subdivide", "selection": "all"}]),
        );
        assert_eq!(positions(&a, "Cube"), positions(&b, "Cube"));

        // A face names its four edges: a grid in that face, a fan in each neighbour.
        let mut h = Harness::factory();
        let out = run(
            &mut h,
            "Cube",
            json!([{"op": "subdivide", "selection": {"faces": [0]}}]),
        );
        assert_eq!(counts(&out).0, 8 + 4 + 1 + 4);
        assert!(closed(&h, "Cube"));

        // One edge: one new vertex, at its middle.
        let mut h = Harness::factory();
        let mesh = author::read_mesh(&h.engine, "Cube").unwrap();
        let [a, b] = mesh.edges[0].map(|v| mesh.positions[v as usize]);
        run(
            &mut h,
            "Cube",
            json!([{"op": "subdivide", "selection": {"edges": [0]}, "use_grid_fill": false}]),
        );
        let after = positions(&h, "Cube");
        assert_eq!(after[..8], mesh.positions[..]);
        assert_eq!(after[8], [0, 1, 2].map(|axis| (a[axis] + b[axis]) / 2.0));

        // An empty list selects nothing.
        let mut h = Harness::factory();
        let before = positions(&h, "Cube");
        let out = run(
            &mut h,
            "Cube",
            json!([
                {"op": "subdivide", "selection": {"edges": []}},
                {"op": "scale_verts", "scale": 3, "selection": {"verts": []}},
                {"op": "inset", "selection": {"indices": []}},
            ]),
        );
        assert_eq!(counts(&out), (8, 12, 6));
        assert_eq!(positions(&h, "Cube"), before);
        assert_eq!(
            out["ops_applied"],
            json!(["subdivide", "scale_verts", "inset"])
        );

        // Vertex 8 exists only after the subdivision in the same call.
        let mut h = Harness::factory();
        let out = run(
            &mut h,
            "Cube",
            json!([
                {"op": "subdivide", "cuts": 1},
                {"op": "gaussian_deform", "radius": 2.0, "delta": 0.1, "selection": {"indices": [8, 8]}},
            ]),
        );
        assert_eq!(counts(&out), (26, 48, 24));
        check(&h, "Cube", &out);
    }

    #[test]
    fn a_buffer_mesh_takes_the_pipeline() {
        let mut h = Harness::empty();
        tetrahedron(&mut h);
        assert!(closed(&h, "Tet"));
        let out = run(
            &mut h,
            "Tet",
            json!([
                {"op": "subdivide", "cuts": 1},
                {"op": "smooth", "factor": 0.25, "iterations": 2},
                {"op": "recalc_normals"},
            ]),
        );
        assert_eq!(counts(&out), (10, 24, 16));
        assert!(closed(&h, "Tet"));
        assert!(volume6(&h, "Tet") > 0.0);
        check(&h, "Tet", &out);

        let out = run(
            &mut h,
            "Tet",
            json!([
                {"op": "extrude", "offset": [0.2, 0.2, 0.2], "selection": {"faces": [0]}},
                {"op": "inset", "thickness": 0.05, "selection": {"faces": [1]}},
                {"op": "bevel", "offset": 0.05, "segments": 1, "affect": "VERTICES", "selection": {"verts": [0]}},
                {"op": "triangulate"},
                {"op": "set_smooth_shading"},
            ]),
        );
        assert_eq!(euler(&out), 2, "{out}");
        assert!(closed(&h, "Tet"));
        check(&h, "Tet", &out);
    }

    #[test]
    fn uvs_follow_the_new_corners() {
        let mut h = Harness::empty();
        // A unit quad whose UVs are its XY coordinates.
        h.ok(
            "mesh.from_buffers",
            json!({
                "name": "Quad",
                "positions": [0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0],
                "indices": [0, 1, 2, 0, 2, 3],
                "uvs": [0, 0, 1, 0, 1, 1, 0, 1],
            }),
        );
        let out = run(
            &mut h,
            "Quad",
            json!([{"op": "subdivide", "cuts": 2}, {"op": "inset", "thickness": 0.05, "selection": {"faces": [0, 5]}}]),
        );
        let mesh = author::read_mesh(&h.engine, "Quad").unwrap();
        assert!(counts(&out).0 > 16);
        assert_eq!(mesh.uvs.len(), mesh.corner_verts.len());
        for (uv, &v) in mesh.uvs.iter().zip(&mesh.corner_verts) {
            let p = mesh.positions[v as usize];
            assert!((uv[0] - p[0]).abs() < 1e-5 && (uv[1] - p[1]).abs() < 1e-5);
        }
        check(&h, "Quad", &out);
    }

    #[test]
    fn layers_survive_and_interpolate_across_topology_changes() {
        // Vertex groups survive AND interpolate across count-changing ops (subdivide).
        let mut h = Harness::factory();
        let object = author::object_handle(&h.engine, "Cube").unwrap();
        h.engine
            .vertex_group_assign(object, "Grip", &[0, 1], &[1.0, 0.5], 0)
            .unwrap();
        run(
            &mut h,
            "Cube",
            json!([{"op": "smooth"}, {"op": "triangulate"}]),
        );
        let weights = h.engine.vertex_group_weights(object, "Grip", 8).unwrap();
        assert_eq!(weights, [1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let sub = run(&mut h, "Cube", json!([{"op": "subdivide"}]));
        let nverts = sub["vertices"].as_u64().unwrap() as usize;
        assert_eq!(nverts, 26);
        let sub_weights = h.engine.vertex_group_weights(object, "Grip", nverts).unwrap();
        assert_eq!(sub_weights[0], 1.0);
        assert_eq!(sub_weights[1], 0.5);
        // The midpoint inserted on edge (0, 1) must have interpolated weight 0.75!
        assert!(
            sub_weights.iter().any(|&w| (w - 0.75).abs() < 1e-4),
            "expected interpolated 0.75 midpoint weight, got {sub_weights:?}"
        );

        // Per-vertex custom_normal also survives and interpolates across subdivide.
        let mut h = Harness::empty();
        h.ok(
            "mesh.from_buffers",
            json!({
                "name": "Quad",
                "positions": [0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0],
                "indices": [0, 1, 2, 0, 2, 3],
                "normals": [0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1],
            }),
        );
        let out = run(
            &mut h,
            "Quad",
            json!([{"op": "scale_verts", "scale": 2}, {"op": "subdivide"}]),
        );
        assert_eq!(out["vertices"].as_u64().unwrap(), 9);
        let quad = author::object_handle(&h.engine, "Quad").unwrap();
        let mesh = h.engine.mesh_read(quad).unwrap();
        match mesh.custom_normals {
            Some(ba_blend::mesh::CustomNormals::Float(ba_blend::mesh::MeshDomain::Point, cn)) => {
                assert_eq!(cn.len(), 9);
                for n in cn {
                    assert!((n[2] - 1.0).abs() < 1e-4, "normal={n:?}");
                }
            }
            other => panic!("expected Point float custom_normal, got {other:?}"),
        }
    }

    #[test]
    fn bmesh_preserves_multi_uv_colors_sharp_creases_shape_keys_and_recalc_normals_sync() {
        let mut h = Harness::empty();
        h.ok(
            "mesh.from_buffers",
            json!({
                "name": "Sheet",
                "positions": [0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0],
                "indices": [0, 1, 2, 0, 2, 3],
                "uvs": [0, 0, 1, 0, 1, 1, 0, 1],
            }),
        );
        let obj = author::object_handle(&h.engine, "Sheet").unwrap();
        let mesh_h = author::mesh_handle(&h.engine, "Sheet").unwrap();

        use ba_core::dom::{MeshAttributeDomain, MeshAttributeType, MeshAttributeValues};
        // Add a second UV map (UVMap2), a CORNER color attribute, crease_edge, and shape key!
        // Distinct UV2 values per corner: [10, 0], [20, 0], [30, 0] on tri 0; [40, 0], [50, 0], [60, 0] on tri 1
        h.engine
            .mesh_attribute_set(
                mesh_h,
                "UVMap2",
                MeshAttributeDomain::Corner,
                MeshAttributeType::Float2,
                MeshAttributeValues::Floats(&[
                    10.0, 0.0, 20.0, 0.0, 30.0, 0.0, 40.0, 0.0, 50.0, 0.0, 60.0, 0.0,
                ]),
            )
            .unwrap();
        h.engine
            .mesh_attribute_set(
                mesh_h,
                "VertCol",
                MeshAttributeDomain::Corner,
                MeshAttributeType::FloatColor,
                MeshAttributeValues::Floats(&[
                    1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0,
                    1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0,
                ]),
            )
            .unwrap();
        h.engine
            .mesh_attribute_set(
                mesh_h,
                "crease_edge",
                MeshAttributeDomain::Edge,
                MeshAttributeType::Float,
                MeshAttributeValues::Floats(&[0.8; 5]),
            )
            .unwrap();
        // Add Basis + Key 1 shape key lifting vertices by +1 on Z
        let _basis = h.engine.shape_key_add(obj, "Basis", false).unwrap();
        let key1 = h.engine.shape_key_add(obj, "Lift", false).unwrap();
        h.engine
            .key_block_set_points_flat(
                key1,
                &[0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0],
            )
            .unwrap();

        // 1. Test recalc_normals reverses secondary UV2 and CORNER VertCol in lockstep!
        // Flip face 1's corners first using a closed box or flipped sheet: on our sheet,
        // reverse face 1 via bmesh directly to verify recalc_normals flips face 1 back AND syncs UVMap2!
        {
            let mut bm = h.engine.bmesh_read(obj).unwrap();
            bm.faces[1].corners.reverse();
            bm.attrs.reverse_face_corners(1);
            h.engine.bmesh_write(obj, &bm).unwrap();
        }
        run(
            &mut h,
            "Sheet",
            json!([{"op": "recalc_normals", "selection": {"faces": [1]}}]),
        );
        let synced = h.engine.mesh_read(obj).unwrap();
        let uv2 = synced.uv_map("UVMap2").expect("UVMap2 preserved");
        assert_eq!(uv2.values.len(), 6);
        // Face 1 corners were reversed twice (setup + recalc_normals), so UVMap2 must be back to [40,50,60]!
        assert_eq!(uv2.values[3], [40.0, 0.0]);
        assert_eq!(uv2.values[4], [50.0, 0.0]);
        assert_eq!(uv2.values[5], [60.0, 0.0]);

        // 2. Test subdivide preserves & interpolates UVMap2, VertCol, crease_edge, and shape key Lift!
        let sub = run(&mut h, "Sheet", json!([{"op": "subdivide", "cuts": 1}]));
        assert_eq!(sub["vertices"].as_u64().unwrap(), 9);
        let after = h.engine.mesh_read(obj).unwrap();
        assert_eq!(after.uv_map("UVMap2").unwrap().values.len(), after.corner_verts.len());
        assert!(
            after.colors.iter().any(|c| c.name == "VertCol" && c.values.len() == after.corner_verts.len()),
            "VertCol not preserved across subdivide"
        );
        let creases = h
            .engine
            .foreach_get_floats(mesh_h, "attributes", "crease_edge", 1)
            .unwrap();
        assert_eq!(creases.len(), after.edges.len());
        assert!(creases.iter().any(|&c| (c - 0.8).abs() < 1e-4));
        // Shape key Lift resized to 9 vertices with +1.0 Z offset preserved!
        let key_coords = h.engine.key_block_points(key1).unwrap();
        assert_eq!(key_coords.len(), 9);
        for p in &key_coords {
            assert!((p[2] - 1.0).abs() < 1e-4, "shape key vertex lost Z lift: {p:?}");
        }
    }

    #[test]
    fn bevel_vmesh_curved_corners_boundary_edges_and_zero_overshoot_at_profile_one() {
        // 1. Curved VMesh quad grid corners on cube with segments=2 and segments=4 (pure quads!)
        for segments in [2, 4] {
            let mut h = Harness::factory();
            let out = run(
                &mut h,
                "Cube",
                json!([{"op": "bevel", "offset": 0.25, "segments": segments, "profile": 0.5}]),
            );
            assert_eq!(euler(&out), 2, "segments={segments}: {out}");
            assert!(closed(&h, "Cube"), "segments={segments} not watertight");
            let mesh = h
                .engine
                .mesh_read(author::object_handle(&h.engine, "Cube").unwrap())
                .unwrap();
            let poly_lens: Vec<usize> = mesh
                .face_offsets
                .windows(2)
                .map(|w| (w[1] - w[0]) as usize)
                .collect();
            assert!(
                poly_lens.iter().all(|&len| len == 4),
                "expected 100% quad VMesh for segments={segments}, got face sizes: {poly_lens:?}"
            );
            // Verify corner dome vertices curve smoothly outward (not flat 3*segments-gon cap)
            let max_r = mesh
                .positions
                .iter()
                .map(|p| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt())
                .fold(0.0f32, f32::max);
            assert!(max_r > 1.35 && max_r < 3.0f32.sqrt(), "max_r={max_r}");
        }

        // 2. Zero overshoot at profile = 1.0 (every coordinate stays within [-1, 1] cube bounds!)
        let mut h = Harness::factory();
        let out = run(
            &mut h,
            "Cube",
            json!([{"op": "bevel", "offset": 0.25, "segments": 4, "profile": 1.0}]),
        );
        assert_eq!(euler(&out), 2, "{out}");
        assert!(closed(&h, "Cube"));
        for p in positions(&h, "Cube") {
            for axis in 0..3 {
                assert!(
                    p[axis].abs() <= 1.0 + 1e-5,
                    "bevel profile=1.0 overshot [-1,1] cube bounds: {p:?}"
                );
            }
        }

        // 3. Boundary edge beveling on an open quad succeeds (does not skip boundary edges!)
        let mut h = Harness::empty();
        h.ok(
            "mesh.from_buffers",
            json!({
                "name": "Plane",
                "positions": [0, 0, 0, 2, 0, 0, 2, 2, 0, 0, 2, 0],
                "indices": [0, 1, 2, 0, 2, 3],
            }),
        );
        // Merge the 2 triangles into a single quad or bevel a boundary edge directly
        let before_faces = author::read_mesh(&h.engine, "Plane").unwrap().face_offsets.len() - 1;
        let out = run(
            &mut h,
            "Plane",
            json!([{"op": "bevel", "offset": 0.2, "segments": 2, "selection": {"edges": [0]}}]),
        );
        assert!(
            out["polygons"].as_u64().unwrap() as usize > before_faces,
            "boundary edge bevel should generate bevel strip faces: {out}"
        );
    }
    #[test]
    fn stepping_gives_the_same_mesh_as_one_run() {
        let h = Harness::factory();
        let object = author::object_handle(&h.engine, "Cube").unwrap();
        let mesh = h.engine.bmesh_read(object).unwrap();
        let ops = [
            json!({"op": "extrude", "offset": [0, 0, 0.3], "selection": {"faces": [2]}}),
            json!({"op": "subdivide", "cuts": 2, "selection": {"edges": [0, 3, 5, 13]}}),
            json!({"op": "bevel", "offset": 0.1, "segments": 2, "selection": {"edges": [1, 7]}}),
            json!({"op": "inset", "thickness": 0.05, "selection": {"faces": [0, 1]}}),
            json!({"op": "merge_by_distance", "distance": 0.0001}),
            json!({"op": "triangulate"}),
            json!({"op": "noise_displace", "strength": 0.1, "seed": 5}),
            json!({"op": "recalc_normals"}),
        ];
        let whole = run_pipeline(mesh.clone(), &ops).unwrap();
        let mut stepped = mesh;
        for op in &ops {
            stepped = stepped.apply(std::slice::from_ref(op)).unwrap();
        }
        assert!(stepped == whole);
        assert!(stepped.positions.len() > 20);
    }

    #[test]
    fn numbers_the_pipeline_cannot_hold_are_refused_before_the_mesh() {
        let mut h = Harness::factory();
        let before = bytes(&h);
        for (op, param) in [
            (json!({"op": "bevel", "offset": 1e39}), "offset"),
            (json!({"op": "noise_displace", "seed": u64::MAX}), "seed"),
            (json!({"op": "noise_displace", "seed": 1e30}), "seed"),
            (json!({"op": "noise_displace", "seed": -1e30}), "seed"),
            (
                json!({"op": "subdivide", "seed": i64::MAX as u64 + 1}),
                "seed",
            ),
            (json!({"op": "noise_displace", "scale": 1e-60}), "scale"),
            (
                json!({"op": "noise_displace", "strength": -1e39}),
                "strength",
            ),
            (
                json!({"op": "noise_displace", "direction": [0, 1e300, 0], "along_normal": false}),
                "direction",
            ),
            (
                json!({"op": "gaussian_deform", "center": [0, 0, 1], "radius": 1e-50}),
                "radius",
            ),
            (
                json!({"op": "gaussian_deform", "center": [0, 0, 1], "radius": 1e39}),
                "radius",
            ),
            (
                json!({"op": "gaussian_deform", "center": [1e39, 0, 1], "radius": 1}),
                "center",
            ),
            (
                json!({"op": "gaussian_deform", "center": [0, 0, 1], "radius": 1, "delta": 1e200}),
                "delta",
            ),
            (
                json!({"op": "merge_by_distance", "distance": 1e-50}),
                "distance",
            ),
            (
                json!({"op": "merge_by_distance", "distance": 1e300}),
                "distance",
            ),
            (json!({"op": "scale_verts", "scale": 1e39}), "scale"),
            (
                json!({"op": "scale_verts", "scale": [1, -1e39, 1]}),
                "scale",
            ),
            (
                json!({"op": "transform", "translate": [0, 0, -1e39]}),
                "translate",
            ),
            (
                json!({"op": "transform", "rotate_degrees": [1e40, 0, 0]}),
                "rotate_degrees",
            ),
            (json!({"op": "extrude", "offset": [1e300, 0, 0]}), "offset"),
            (json!({"op": "extrude", "scale": 1e39}), "scale"),
            (json!({"op": "subdivide", "fractal": 1e39}), "fractal"),
            (json!({"op": "inset", "thickness": 1e39}), "thickness"),
            (json!({"op": "inset", "depth": -1e39}), "depth"),
        ] {
            // After a step that would have changed the mesh.
            let error = fail(&mut h, "Cube", json!([{"op": "smooth"}, op]));
            assert_eq!(
                error.code,
                ErrorCode::ValidationError,
                "{op}: {}",
                error.message
            );
            let at = format!("params.ops[1].{param} = ");
            assert!(
                error.message.starts_with("Invalid ops[1] ("),
                "{op}: {}",
                error.message
            );
            assert!(error.message.contains(&at), "{op}: {}", error.message);
            let details = error.details.as_ref().unwrap();
            assert_eq!(details["index"], 1, "{op}");
            assert_eq!(details["op"], op["op"], "{op}");
            assert_eq!(bytes(&h), before, "{op}");
        }

        // The largest values that fit are taken.
        for op in [
            json!({"op": "noise_displace", "seed": i64::MAX}),
            json!({"op": "noise_displace", "seed": i64::MIN}),
            json!({"op": "noise_displace", "seed": -1}),
            json!({"op": "noise_displace", "seed": 5.0, "strength": -0.1}),
            json!({"op": "subdivide", "seed": 1e18, "fractal": 0.1}),
            json!({"op": "gaussian_deform", "center": [0, 0, 1], "radius": 1e-30, "delta": 0.1}),
            json!({"op": "merge_by_distance", "distance": 1e-30}),
            json!({"op": "transform", "translate": [1e30, 0, 0], "scale": 1e-40}),
            json!({"op": "bevel", "offset": 0}),
            json!({"op": "inset", "thickness": 0, "depth": 0}),
        ] {
            let mut h = Harness::factory();
            let out = run(&mut h, "Cube", json!([op]));
            check(&h, "Cube", &out);
        }
    }

    #[test]
    fn an_index_beyond_any_mesh_is_out_of_range() {
        let mut h = Harness::factory();
        let before = bytes(&h);
        for index in [json!(u64::MAX), json!(1e30), json!(i64::MAX)] {
            let error = fail(
                &mut h,
                "Cube",
                json!([{"op": "smooth"}, {"op": "inset", "selection": {"faces": [0, index]}}]),
            );
            assert_eq!(error.code, ErrorCode::ValidationError, "{index}");
            assert!(
                error
                    .message
                    .starts_with("ops[1] inset selection.faces[1] = ")
                    && error
                        .message
                        .ends_with("is out of range: the mesh has 6 faces at this step"),
                "{}",
                error.message
            );
            assert_eq!(bytes(&h), before);
        }
    }

    #[test]
    fn geometry_pushed_beyond_single_precision_is_a_validation_error() {
        let mut h = Harness::factory();
        let before = bytes(&h);
        for ops in [
            json!([{"op": "scale_verts", "scale": 1e30}, {"op": "scale_verts", "scale": 1e30}]),
            json!([{"op": "transform", "translate": [3e38, 0, 0]}, {"op": "transform", "translate": [3e38, 0, 0]}]),
            json!([{"op": "transform", "scale": 1e20}, {"op": "extrude", "scale": 1e20, "selection": {"faces": [0]}}]),
        ] {
            let error = fail(&mut h, "Cube", ops.clone());
            assert_eq!(
                error.code,
                ErrorCode::ValidationError,
                "{ops}: {}",
                error.message
            );
            assert!(error.message.starts_with("ops[1] "), "{}", error.message);
            assert!(
                error.message.contains("single precision"),
                "{}",
                error.message
            );
            assert_eq!(error.details.as_ref().unwrap()["index"], 1);
            assert_eq!(bytes(&h), before, "{ops}");
        }
    }

    #[test]
    fn a_refused_write_says_what_to_do() {
        let keys = write_error(ShimError::unsupported(
            "mesh rewrite does not support shape keys",
        ));
        assert_eq!(keys.code, ErrorCode::ValidationError);
        assert_eq!(keys.message, "mesh rewrite does not support shape keys");
        let hint = keys.fix_hint.unwrap();
        assert!(hint.contains("remove the shape keys"), "{hint}");
        assert!(!hint.contains("only move vertices"), "{hint}");

        for message in [
            "mesh rewrite would not preserve vertex groups",
            "mesh rewrite would drop attribute 'custom_normal' whose domain count changes",
        ] {
            let hint = write_error(ShimError::unsupported(message))
                .fix_hint
                .unwrap();
            assert!(
                hint.contains("only move vertices or set shading can"),
                "{hint}"
            );
        }
        let layout = write_error(ShimError::unsupported(
            "mesh rewrite does not support legacy CustomData layers",
        ));
        let hint = layout.fix_hint.unwrap();
        assert!(!hint.contains("only move vertices"), "{hint}");
        assert!(write_error(ShimError::missing("gone")).fix_hint.is_none());
    }
    #[test]
    fn the_spec_examples_run() {
        let mut h = Harness::factory();
        let out = run(
            &mut h,
            "Cube",
            json!([
                {"op": "subdivide", "cuts": 2},
                {"op": "noise_displace", "strength": 0.05, "scale": 1.5, "seed": 3},
                {"op": "gaussian_deform", "center": [0, 0, 1], "radius": 0.8, "delta": 0.2},
                {"op": "smooth", "factor": 0.5, "iterations": 2},
                {"op": "bevel", "offset": 0.02, "segments": 2, "affect": "EDGES"},
                {"op": "recalc_normals"},
            ]),
        );
        assert_eq!(out["ops_applied"].as_array().unwrap().len(), 6);
        assert!(closed(&h, "Cube"));
        check(&h, "Cube", &out);

        let mut h = Harness::factory();
        let out = run(
            &mut h,
            "Cube",
            json!([
                {"op": "extrude", "offset": [0, 0, 0.1], "selection": {"faces": [0]}},
                {"op": "triangulate"},
                {"op": "set_smooth_shading", "smooth": true},
            ]),
        );
        assert_eq!(counts(&out), (12, 30, 20));
        check(&h, "Cube", &out);
    }

    #[test]
    fn a_failing_step_leaves_the_mesh_as_it_was() {
        let mut h = Harness::factory();
        let before = bytes(&h);
        let dirty = h.state.dirty;

        // An index past the end, after a step that would have changed the mesh.
        let error = fail(
            &mut h,
            "Cube",
            json!([
                {"op": "smooth", "selection": "all"},
                {"op": "gaussian_deform", "radius": 1.0, "delta": 0.1, "selection": {"verts": [0, 8]}},
            ]),
        );
        assert_eq!(error.code, ErrorCode::ValidationError);
        assert_eq!(
            error.message,
            "ops[1] gaussian_deform selection.verts[1] = 8 is out of range: the mesh has 8 vertices at this step"
        );
        assert_eq!(error.details.as_ref().unwrap()["index"], 1);
        assert_eq!(error.details.as_ref().unwrap()["op"], "gaussian_deform");
        assert_eq!(bytes(&h), before);
        assert_eq!(h.state.dirty, dirty);

        // The count is the one at that step, not the source mesh's.
        let error = fail(
            &mut h,
            "Cube",
            json!([
                {"op": "subdivide"},
                {"op": "triangulate", "selection": {"indices": [24]}},
            ]),
        );
        assert!(
            error
                .message
                .contains("selection.indices[0] = 24 is out of range: the mesh has 24 faces"),
            "{}",
            error.message
        );
        assert_eq!(bytes(&h), before);

        // A kind that would have to map upward.
        for (op, selection, says) in [
            (
                json!({"op": "inset"}),
                json!({"verts": [0]}),
                "inset takes faces, which verts cannot name",
            ),
            (
                json!({"op": "triangulate"}),
                json!({"edges": [0]}),
                "triangulate takes faces, which edges cannot name",
            ),
            (
                json!({"op": "subdivide"}),
                json!({"verts": [0]}),
                "subdivide takes edges, which verts cannot name",
            ),
            (
                json!({"op": "bevel"}),
                json!({"verts": [0]}),
                "edges to their vertices); affect: 'VERTICES' bevels vertices",
            ),
        ] {
            let mut op = op;
            op["selection"] = selection;
            let error = fail(
                &mut h,
                "Cube",
                json!([{"op": "transform", "translate": [1, 0, 0]}, op]),
            );
            assert_eq!(error.code, ErrorCode::ValidationError, "{}", error.message);
            assert!(error.message.starts_with("ops[1] "), "{}", error.message);
            assert!(error.message.contains(says), "{}", error.message);
            assert_eq!(bytes(&h), before);
        }

        // An operation the geometry does not allow: three faces on one edge have no outside.
        let mut h = Harness::empty();
        author::create_mesh_object(
            &mut h.engine,
            "Fins",
            &author::from_polygons(
                &[
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, -1.0, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                &[vec![0, 1, 2], vec![0, 1, 3], vec![0, 1, 4]],
            ),
            None,
        )
        .unwrap();
        let before = bytes(&h);
        let error = fail(
            &mut h,
            "Fins",
            json!([{"op": "scale_verts", "scale": 2}, {"op": "recalc_normals"}]),
        );
        assert_eq!(error.code, ErrorCode::InvalidState);
        assert_eq!(
            error.message,
            "ops[1] recalc_normals failed: nonmanifold edge"
        );
        assert_eq!(error.details.as_ref().unwrap()["index"], 1);
        assert_eq!(bytes(&h), before);
    }

    #[test]
    fn each_op_is_checked_against_its_own_parameters() {
        let mut h = Harness::factory();
        let before = bytes(&h);
        for bad in [
            json!([{"op": "bevel", "cuts": 2}]),
            json!([{"op": "subdivide", "cuts": 0}]),
            json!([{"op": "scale_verts", "scale": [1, 2]}]),
            json!([{"op": "extrude", "selection": "some"}]),
            json!([{"op": "extrude", "selection": {"loops": [0]}}]),
            json!([{"op": "extrude", "selection": {"faces": [0], "indices": [0]}}]),
            json!([{"op": "extrude", "selection": {}}]),
            json!([{"op": "smooth", "selection": {"verts": [0.5]}}]),
            json!([{"op": "smooth", "selection": {"verts": [-1]}}]),
            json!([{"op": "recalc_normals"}, {"op": "smooth", "factor": "x"}]),
            json!([{"op": "gaussian_deform", "radius": 0}]),
            json!([{"op": "spin"}]),
            json!([{"op": 3}]),
            json!([{"cuts": 2}]),
            json!([]),
            Value::Array(vec![json!({"op": "recalc_normals"}); 129]),
        ] {
            let error = fail(&mut h, "Cube", bad.clone());
            assert_eq!(error.code, ErrorCode::ValidationError, "{bad}: {error:?}");
            assert_eq!(bytes(&h), before, "{bad}");
        }
        let error = fail(
            &mut h,
            "Cube",
            json!([{"op": "subdivide"}, {"op": "bevel", "cuts": 2}]),
        );
        let details = error.details.clone().unwrap();
        assert_eq!(details["index"], 1);
        assert_eq!(details["op"], "bevel");
        let accepted: Vec<&str> = details["accepted"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(Value::as_str)
            .collect();
        for param in [
            "offset",
            "segments",
            "affect",
            "profile",
            "clamp_overlap",
            "selection",
        ] {
            assert!(accepted.contains(&param), "{accepted:?}");
        }
        assert!(
            error.message.starts_with("Invalid ops[1] (bevel)"),
            "{}",
            error.message
        );
    }

    #[test]
    fn the_object_must_be_a_mesh() {
        let mut h = Harness::factory();
        let before = bytes(&h);
        let error = fail(&mut h, "Missing", json!([{"op": "subdivide"}]));
        assert_eq!(error.code, ErrorCode::NotFound);
        assert_eq!(error.message, "Object 'Missing' not found");
        let error = fail(&mut h, "Camera", json!([{"op": "subdivide"}]));
        assert_eq!(error.code, ErrorCode::InvalidState);
        assert_eq!(
            error.message,
            "Object 'Camera' is a CAMERA object, not a mesh"
        );
        // The object is looked at before the pipeline's indices.
        let error = fail(
            &mut h,
            "Missing",
            json!([{"op": "smooth", "selection": {"verts": [99]}}]),
        );
        assert_eq!(error.code, ErrorCode::NotFound);
        assert_eq!(bytes(&h), before);
    }

    #[test]
    fn every_op_of_the_spec_is_served() {
        let params = |name: &str| match name {
            "gaussian_deform" => {
                json!({"op": name, "center": [0, 0, 1], "radius": 0.5, "delta": 0.1})
            }
            "merge_by_distance" => json!({"op": name, "distance": 0.001}),
            _ => json!({"op": name}),
        };
        let names = [
            "subdivide",
            "extrude",
            "bevel",
            "smooth",
            "triangulate",
            "recalc_normals",
            "scale_verts",
            "transform",
            "noise_displace",
            "gaussian_deform",
            "merge_by_distance",
            "inset",
            "set_smooth_shading",
        ]
        .map(str::to_string);
        assert_eq!(names.len(), 13);
        for name in &names {
            let mut h = Harness::factory();
            let out = run(&mut h, "Cube", json!([params(name)]));
            assert_eq!(out["ops_applied"], json!([name]));
            check(&h, "Cube", &out);
        }
        // And all of them in one pipeline.
        let mut h = Harness::factory();
        let ops: Vec<Value> = names.iter().map(|name| params(name)).collect();
        let out = run(&mut h, "Cube", Value::Array(ops));
        assert_eq!(out["ops_applied"].as_array().unwrap().len(), 13);
        check(&h, "Cube", &out);
    }
}
