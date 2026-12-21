//! `bpy.ops` operators the host runs itself, on the document engine: the mesh primitives and
//! the object operators a program builds a scene with. An operator not listed here runs in the
//! `bl_ops` module when it has a body there, and is otherwise refused by name.

use super::origin::canonical_operator;
use super::rna::{not_serving, refused, thrown};
use super::scope::{Run, with_run};
use ba_core::dom::{Handle, Kind, ShimError, mesh::MeshGeometry};
use ba_protocol::CommandError;
use psychoscript::HostValue;
use serde_json::{Map, Value, json};
use std::f32::consts::{PI, TAU};
use std::time::Instant;

type Rna<T> = Result<T, ShimError>;

/// The operators with a native body, each with the keywords it takes.
const NATIVE: &[(&str, &[&str])] = &[
    ("mesh.primitive_plane_add", &["size"]),
    ("mesh.primitive_cube_add", &["size"]),
    (
        "mesh.primitive_uv_sphere_add",
        &["segments", "ring_count", "radius"],
    ),
    (
        "mesh.primitive_cylinder_add",
        &["vertices", "radius", "depth", "end_fill_type"],
    ),
    (
        "mesh.primitive_cone_add",
        &["vertices", "radius1", "radius2", "depth", "end_fill_type"],
    ),
    (
        "mesh.primitive_grid_add",
        &["x_subdivisions", "y_subdivisions", "size"],
    ),
    (
        "mesh.primitive_circle_add",
        &["vertices", "radius", "fill_type"],
    ),
    ("object.empty_add", &["type", "radius"]),
    ("object.camera_add", &[]),
    ("object.light_add", &["type", "radius"]),
    ("object.select_all", &["action"]),
    ("object.delete", &["use_global", "confirm"]),
    ("object.shade_smooth", &["keep_sharp_edges"]),
    ("object.shade_flat", &["keep_sharp_edges"]),
];

/// The keywords every operator that adds an object takes.
const PLACEMENT: &[&str] = &[
    "location",
    "rotation",
    "scale",
    "align",
    "enter_editmode",
    "calc_uvs",
];

fn spec(canonical: &str) -> Option<&'static [&'static str]> {
    NATIVE
        .iter()
        .find(|(id, _)| *id == canonical)
        .map(|(_, keys)| *keys)
}

fn name_of(args: &[HostValue]) -> Option<String> {
    match args.first() {
        Some(HostValue::String(s)) => Some(canonical_operator(&s.to_string_lossy())),
        _ => None,
    }
}

/// `__rna.hasop(id)`: whether the host has a native body for the operator.
pub(super) fn has(args: Vec<HostValue>) -> Result<HostValue, HostValue> {
    Ok(HostValue::Bool(
        name_of(&args).is_some_and(|id| spec(&id).is_some()),
    ))
}

fn number(kwargs: &Map<String, Value>, key: &str, default: f64, min: f64, max: f64) -> Rna<f32> {
    match kwargs.get(key) {
        None | Some(Value::Null) => Ok(default as f32),
        Some(value) => match value.as_f64() {
            Some(n) if n.is_finite() && (min..=max).contains(&n) => Ok(n as f32),
            Some(_) => Err(ShimError::range(format!("'{key}' is outside {min}..{max}"))),
            None => Err(ShimError::value(format!("'{key}' expects a number"))),
        },
    }
}

fn count(kwargs: &Map<String, Value>, key: &str, default: u32, min: u32, max: u32) -> Rna<usize> {
    let n = number(
        kwargs,
        key,
        f64::from(default),
        f64::from(min),
        f64::from(max),
    )?;
    if n.fract() != 0. {
        return Err(ShimError::value(format!("'{key}' expects a whole number")));
    }
    Ok(n as usize)
}

fn choice<'a>(
    kwargs: &'a Map<String, Value>,
    key: &str,
    default: &'a str,
    items: &[&str],
) -> Rna<&'a str> {
    let value = match kwargs.get(key) {
        None | Some(Value::Null) => default,
        Some(Value::String(s)) => s.as_str(),
        Some(_) => return Err(ShimError::value(format!("'{key}' expects a string"))),
    };
    if !items.contains(&value) {
        return Err(ShimError::value(format!(
            "'{value}' is not an enum item of '{key}' (use {})",
            items.join(", ")
        )));
    }
    Ok(value)
}

struct Shape {
    positions: Vec<[f32; 3]>,
    faces: Vec<Vec<i32>>,
    edges: Vec<[i32; 2]>,
}

fn ring(count: usize, radius: f32, z: f32) -> impl Iterator<Item = [f32; 3]> {
    (0..count).map(move |i| {
        let angle = TAU * i as f32 / count as f32;
        [radius * angle.cos(), radius * angle.sin(), z]
    })
}

fn plane(size: f32) -> Shape {
    let h = size / 2.;
    Shape {
        positions: vec![[-h, -h, 0.], [h, -h, 0.], [-h, h, 0.], [h, h, 0.]],
        faces: vec![vec![0, 1, 3, 2]],
        edges: Vec::new(),
    }
}

fn cube(size: f32) -> Shape {
    let h = size / 2.;
    let positions = (0..8)
        .map(|i| {
            let sign = |bit: i32| if i & bit != 0 { h } else { -h };
            [sign(4), sign(2), sign(1)]
        })
        .collect();
    Shape {
        positions,
        faces: vec![
            vec![0, 1, 3, 2],
            vec![2, 3, 7, 6],
            vec![6, 7, 5, 4],
            vec![4, 5, 1, 0],
            vec![2, 6, 4, 0],
            vec![7, 3, 1, 5],
        ],
        edges: Vec::new(),
    }
}

fn uv_sphere(segments: usize, rings: usize, radius: f32) -> Shape {
    let mut positions = vec![[0., 0., radius]];
    for i in 1..rings {
        let polar = PI * i as f32 / rings as f32;
        positions.extend(ring(segments, radius * polar.sin(), radius * polar.cos()));
    }
    positions.push([0., 0., -radius]);
    let at = |ring: usize, segment: usize| (1 + (ring - 1) * segments + segment % segments) as i32;
    let bottom = (positions.len() - 1) as i32;
    let mut faces = Vec::with_capacity(segments * rings);
    for j in 0..segments {
        faces.push(vec![0, at(1, j), at(1, j + 1)]);
    }
    for i in 1..rings - 1 {
        for j in 0..segments {
            faces.push(vec![at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)]);
        }
    }
    for j in 0..segments {
        faces.push(vec![bottom, at(rings - 1, j + 1), at(rings - 1, j)]);
    }
    Shape {
        positions,
        faces,
        edges: Vec::new(),
    }
}

/// A cylinder, or a cone when one radius is zero.
fn frustum(vertices: usize, bottom: f32, top: f32, depth: f32, caps: &str) -> Shape {
    let n = vertices as i32;
    let h = depth / 2.;
    let mut positions: Vec<[f32; 3]> = ring(vertices, bottom, -h).collect();
    let mut faces = Vec::new();
    let next = |j: i32| (j + 1) % n;
    if top == 0. {
        positions.push([0., 0., h]);
        for j in 0..n {
            faces.push(vec![j, next(j), n]);
        }
    } else {
        positions.extend(ring(vertices, top, h));
        for j in 0..n {
            faces.push(vec![j, next(j), n + next(j), n + j]);
        }
        if caps != "NOTHING" {
            faces.push((n..2 * n).collect());
        }
    }
    if caps != "NOTHING" && bottom != 0. {
        faces.push((0..n).rev().collect());
    }
    Shape {
        positions,
        faces,
        edges: Vec::new(),
    }
}

fn grid(xs: usize, ys: usize, size: f32) -> Shape {
    let mut positions = Vec::with_capacity((xs + 1) * (ys + 1));
    for y in 0..=ys {
        for x in 0..=xs {
            positions.push([
                size * (x as f32 / xs as f32 - 0.5),
                size * (y as f32 / ys as f32 - 0.5),
                0.,
            ]);
        }
    }
    let at = |x: usize, y: usize| (y * (xs + 1) + x) as i32;
    let mut faces = Vec::with_capacity(xs * ys);
    for y in 0..ys {
        for x in 0..xs {
            faces.push(vec![at(x, y), at(x + 1, y), at(x + 1, y + 1), at(x, y + 1)]);
        }
    }
    Shape {
        positions,
        faces,
        edges: Vec::new(),
    }
}

fn circle(vertices: usize, radius: f32, fill: &str) -> Shape {
    let n = vertices as i32;
    let positions = ring(vertices, radius, 0.).collect();
    if fill == "NOTHING" {
        return Shape {
            positions,
            faces: Vec::new(),
            edges: (0..n).map(|j| [j, (j + 1) % n]).collect(),
        };
    }
    Shape {
        positions,
        faces: vec![(0..n).collect()],
        edges: Vec::new(),
    }
}

fn vector3(kwargs: &Map<String, Value>, key: &str) -> Rna<Option<Value>> {
    match kwargs.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(items))
            if items.len() == 3 && items.iter().all(|v| v.as_f64().is_some_and(f64::is_finite)) =>
        {
            Ok(Some(Value::Array(items.clone())))
        }
        Some(_) => Err(ShimError::value(format!("'{key}' expects 3 numbers"))),
    }
}

/// A new object of `data` placed as the operator's keywords say, selected and active alone.
fn add_object(
    run: &mut Run<'_>,
    name: &str,
    data: Option<Handle>,
    kwargs: &Map<String, Value>,
) -> Rna<Handle> {
    if kwargs.get("enter_editmode") == Some(&Value::Bool(true)) {
        return Err(ShimError::unsupported(
            "enter_editmode: this engine has no edit mode; edit the mesh data directly",
        ));
    }
    let object = run.engine.create_object(name, data)?;
    for (key, property) in [
        ("location", "location"),
        ("rotation", "rotation_euler"),
        ("scale", "scale"),
    ] {
        if let Some(value) = vector3(kwargs, key)? {
            run.engine.set_json(object, property, value)?;
        }
    }
    run.engine.select(&[object], Some(object))?;
    Ok(object)
}

fn add_mesh(run: &mut Run<'_>, name: &str, shape: Shape, kwargs: &Map<String, Value>) -> Rna<()> {
    let mesh = run.engine.create(Kind::Mesh, name)?;
    let mut face_offsets = Vec::with_capacity(shape.faces.len() + 1);
    let mut corner_verts = Vec::new();
    if !shape.faces.is_empty() {
        face_offsets.push(0);
        for face in &shape.faces {
            corner_verts.extend_from_slice(face);
            face_offsets.push(corner_verts.len() as i32);
        }
    }
    let geometry = MeshGeometry {
        positions: shape.positions,
        edges: shape.edges,
        sharp_face: vec![true; shape.faces.len()],
        face_offsets,
        corner_verts,
        ..MeshGeometry::default()
    };
    run.engine.mesh_replace(mesh, &geometry)?;
    add_object(run, name, Some(mesh), kwargs)?;
    Ok(())
}

fn scene_objects(run: &Run<'_>) -> Rna<Vec<Handle>> {
    let scene = run.engine.active_scene()?;
    run.engine.collection_items(scene, "objects")
}

fn execute(run: &mut Run<'_>, op: &str, kwargs: &Map<String, Value>) -> Rna<&'static str> {
    const FILL: &[&str] = &["NOTHING", "NGON", "TRIFAN"];
    match op {
        "mesh.primitive_plane_add" => {
            let shape = plane(number(kwargs, "size", 2., 0., 1e6)?);
            add_mesh(run, "Plane", shape, kwargs)?;
        }
        "mesh.primitive_cube_add" => {
            let shape = cube(number(kwargs, "size", 2., 0., 1e6)?);
            add_mesh(run, "Cube", shape, kwargs)?;
        }
        "mesh.primitive_uv_sphere_add" => {
            let shape = uv_sphere(
                count(kwargs, "segments", 32, 3, 100_000)?,
                count(kwargs, "ring_count", 16, 3, 100_000)?,
                number(kwargs, "radius", 1., 0., 1e6)?,
            );
            add_mesh(run, "Sphere", shape, kwargs)?;
        }
        "mesh.primitive_cylinder_add" => {
            let radius = number(kwargs, "radius", 1., 0., 1e6)?;
            let shape = frustum(
                count(kwargs, "vertices", 32, 3, 10_000_000)?,
                radius,
                radius,
                number(kwargs, "depth", 2., 0., 1e6)?,
                choice(kwargs, "end_fill_type", "NGON", FILL)?,
            );
            add_mesh(run, "Cylinder", shape, kwargs)?;
        }
        "mesh.primitive_cone_add" => {
            let shape = frustum(
                count(kwargs, "vertices", 32, 3, 10_000_000)?,
                number(kwargs, "radius1", 1., 0., 1e6)?,
                number(kwargs, "radius2", 0., 0., 1e6)?,
                number(kwargs, "depth", 2., 0., 1e6)?,
                choice(kwargs, "end_fill_type", "NGON", FILL)?,
            );
            add_mesh(run, "Cone", shape, kwargs)?;
        }
        "mesh.primitive_grid_add" => {
            let shape = grid(
                count(kwargs, "x_subdivisions", 10, 1, 10_000)?,
                count(kwargs, "y_subdivisions", 10, 1, 10_000)?,
                number(kwargs, "size", 2., 0., 1e6)?,
            );
            add_mesh(run, "Grid", shape, kwargs)?;
        }
        "mesh.primitive_circle_add" => {
            let shape = circle(
                count(kwargs, "vertices", 32, 3, 10_000_000)?,
                number(kwargs, "radius", 1., 0., 1e6)?,
                choice(kwargs, "fill_type", "NOTHING", FILL)?,
            );
            add_mesh(run, "Circle", shape, kwargs)?;
        }
        "object.empty_add" => {
            let object = add_object(run, "Empty", None, kwargs)?;
            let size = number(kwargs, "radius", 1., 0.0001, 1000.)?;
            run.engine
                .set_json(object, "empty_display_size", json!(size))?;
        }
        "object.camera_add" => {
            let camera = run.engine.create(Kind::Camera, "Camera")?;
            add_object(run, "Camera", Some(camera), kwargs)?;
        }
        "object.light_add" => {
            let kind = choice(kwargs, "type", "POINT", &["POINT", "SUN", "SPOT", "AREA"])?;
            let name = match kind {
                "SUN" => "Sun",
                "SPOT" => "Spot",
                "AREA" => "Area",
                _ => "Point",
            };
            let light = run.engine.create(Kind::Light, name)?;
            run.engine.set_json(light, "type", json!(kind))?;
            add_object(run, name, Some(light), kwargs)?;
        }
        "object.select_all" => {
            let all = scene_objects(run)?;
            let selected = run.engine.selected_objects()?;
            let action = choice(
                kwargs,
                "action",
                "TOGGLE",
                &["TOGGLE", "SELECT", "DESELECT", "INVERT"],
            )?;
            let next: Vec<Handle> = match action {
                "SELECT" => all,
                "DESELECT" => Vec::new(),
                "INVERT" => all
                    .into_iter()
                    .filter(|object| !selected.contains(object))
                    .collect(),
                _ if selected.is_empty() => all,
                _ => Vec::new(),
            };
            let active = run.engine.active_object();
            run.engine.select(&next, active)?;
        }
        "object.delete" => {
            let selected = run.engine.selected_objects()?;
            if selected.is_empty() {
                return Ok("CANCELLED");
            }
            for object in selected {
                run.engine.remove(object)?;
            }
        }
        "object.shade_smooth" | "object.shade_flat" => {
            let smooth = op == "object.shade_smooth";
            let mut any = false;
            for object in run.engine.selected_objects()? {
                let (is_mesh, name) = {
                    let value = run.engine.value(object)?;
                    (value.int("type") == 1, value.id_name().to_owned())
                };
                if is_mesh {
                    run.engine.mesh_set_smooth(&name, smooth)?;
                    any = true;
                }
            }
            if !any {
                return Ok("CANCELLED");
            }
        }
        other => {
            return Err(ShimError::unsupported(format!(
                "bpy.ops.{other} has no native body"
            )));
        }
    }
    Ok("FINISHED")
}

/// `__rna.op(id, kwargs_json | null)`: poll (null) or run a native operator.
pub(super) fn call(args: Vec<HostValue>) -> Result<HostValue, HostValue> {
    let Some(op) = name_of(&args) else {
        return Err(thrown(&ShimError::invalid(
            "bpy.ops: expected an operator id",
        )));
    };
    let poll = !matches!(args.get(1), Some(HostValue::String(_)));
    let kwargs: Value = match args.get(1) {
        Some(HostValue::String(text)) => {
            serde_json::from_str(&text.to_string_lossy()).map_err(|error| {
                thrown(&ShimError::invalid(format!(
                    "bpy.ops.{op}: args is not valid JSON: {error}"
                )))
            })?
        }
        _ => json!({}),
    };
    let empty = Map::new();
    let kwargs = kwargs.as_object().unwrap_or(&empty);
    let name = format!("bpy.ops.{op}");
    let outcome = with_run(|run| {
        if run.cancelled() {
            return Err(HostValue::Interrupt);
        }
        let path = kwargs.get("filepath").and_then(Value::as_str);
        if let Some(error) = run.policy.operator_refusal(&op, path) {
            return Err(refused(run, error));
        }
        let Some(keys) = spec(&op) else {
            let error = ShimError::unsupported(format!(
                "{name} is not available: this engine runs the mesh primitives, object.select_all, object.delete, object.shade_smooth/shade_flat, object.empty_add, object.camera_add and object.light_add natively, and the operators of the bl_ops module; use D, C or a ba command for the rest"
            ));
            return Err(thrown(&error));
        };
        if poll {
            return Ok(HostValue::Bool(true));
        }
        let adds = op.starts_with("mesh.primitive_") || op.ends_with("_add");
        if let Some(unknown) = kwargs.keys().find(|key| {
            !keys.contains(&key.as_str()) && !(adds && PLACEMENT.contains(&key.as_str()))
        }) {
            let error =
                ShimError::invalid(format!("{name}: Unknown operator argument '{unknown}'"));
            return Err(thrown(&error));
        }
        let started = Instant::now();
        run.touched = true;
        let result = execute(run, &op, kwargs).map_err(|mut error| {
            error.message = format!("{name}: {}", error.message);
            error
        });
        let recorded: Result<(), CommandError> = match &result {
            Ok(_) => Ok(()),
            Err(error) => Err(super::rna::shim_command_error(error.clone())),
        };
        run.stats.record(&name, &recorded, None, started);
        match result {
            Ok(status) => Ok(HostValue::array([HostValue::from(status)])),
            Err(error) => Err(thrown(&error)),
        }
    });
    outcome.unwrap_or_else(|| Err(not_serving(&name)))
}
