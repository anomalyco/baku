//! Owned snapshots of Blender mesh arrays, without per-element JS or JSON.
use super::asset::rna::R;
use ba_protocol::{CommandError, ErrorCode};
use psychoscript::{HostValue, TypedArray, TypedKind};

/// Psychoscript owns the buffers after the call. In particular, no RNA pointer
/// can escape a depsgraph update, nor can writing a result change Blender.
fn array<T: bytemuck::Pod>(kind: TypedKind, values: &[T]) -> HostValue {
    let bytes = bytemuck::cast_slice(values).to_vec();
    HostValue::TypedArray(TypedArray::new(kind, bytes).expect("whole typed elements"))
}

// Allocate the VM's final backing store first. Both these RNA raw types
// are four bytes; no intermediate Vec<f32>/Vec<i32> or per-element values.
fn column(items: R, attr: &str, width: usize, kind: TypedKind) -> Result<HostValue, String> {
    let raw = match kind {
        TypedKind::F32 => 5,
        TypedKind::I32 => 0,
        _ => unreachable!("mesh columns are f32 or i32"),
    };
    let count = items.bulk_len(attr, width)?;
    let mut bytes = vec![0; count * 4];
    if count != 0 {
        blender_sys::rna::foreach(items.0, attr, false, &mut bytes, raw, count as u32)
            .map_err(|e| format!("foreach_get('{attr}'): {}", e.message))?;
    }
    Ok(HostValue::TypedArray(
        TypedArray::new(kind, bytes).expect("whole typed elements"),
    ))
}

fn snapshot(mesh: R, normals: bool) -> Result<HostValue, String> {
    let vertices = mesh.ptr("vertices")?;
    let faces = mesh.ptr("polygons")?;
    let mut fields = vec![
        (
            "positions".into(),
            column(vertices, "co", 3, TypedKind::F32)?,
        ),
        (
            "face_vertices".into(),
            column(mesh.ptr("loops")?, "vertex_index", 1, TypedKind::I32)?,
        ),
        (
            "face_sizes".into(),
            column(faces, "loop_total", 1, TypedKind::I32)?,
        ),
        (
            "material_indices".into(),
            column(faces, "material_index", 1, TypedKind::I32)?,
        ),
    ];
    if normals {
        fields.push((
            "normals".into(),
            column(vertices, "normal", 3, TypedKind::F32)?,
        ));
    }
    if let Some(uv) = mesh.ptr("uv_layers")?.opt("active")? {
        fields.push(("uv_name".into(), HostValue::from(uv.string("name")?)));
        fields.push((
            "uvs".into(),
            column(uv.ptr("uv")?, "vector", 2, TypedKind::F32)?,
        ));
    }
    if let Some(color) = mesh.ptr("color_attributes")?.opt("active_color")? {
        fields.push(("color_name".into(), HostValue::from(color.string("name")?)));
        fields.push((
            "color_domain".into(),
            HostValue::from(color.string("domain")?),
        ));
        fields.push((
            "colors".into(),
            column(color.ptr("data")?, "color", 4, TypedKind::F32)?,
        ));
    }
    Ok(HostValue::Object(fields))
}

pub(super) fn mesh_read(
    name: &str,
    evaluated: bool,
    normals: bool,
) -> Result<HostValue, CommandError> {
    with_mesh(name, evaluated, |source| {
        snapshot(source.ptr("data")?, normals)
    })
}

pub(super) fn mesh_distance(name: &str, positions: &[f32]) -> Result<HostValue, CommandError> {
    let (points, remainder) = positions.as_chunks::<3>();
    if !remainder.is_empty() || positions.iter().any(|v| !v.is_finite()) {
        return Err(CommandError::new(
            ErrorCode::ValidationError,
            "positions must contain finite XYZ triples",
        ));
    }
    with_mesh(name, true, |source| {
        let distances = super::spatial::mesh_distances(source, points)?;
        Ok(HostValue::Object(vec![(
            "distances".into(),
            array(TypedKind::F32, &distances),
        )]))
    })
}

fn with_mesh(
    name: &str,
    evaluated: bool,
    read: impl FnOnce(R) -> Result<HostValue, String>,
) -> Result<HostValue, CommandError> {
    let failed = |message: String| {
        CommandError::new(
            ErrorCode::BlenderError,
            format!("Reading mesh '{name}': {message}"),
        )
    };
    let ob = R::data()
        .and_then(|d| d.ptr("objects")?.named(name))
        .map_err(failed)?
        .ok_or_else(|| {
            CommandError::new(ErrorCode::NotFound, format!("No object named '{name}'"))
        })?;
    if ob.string("type").map_err(failed)? != "MESH" {
        return Err(CommandError::new(
            ErrorCode::ValidationError,
            format!("'{name}' is not a mesh object"),
        ));
    }
    // Borrow the evaluated object's mesh directly, never replace or clear
    // a temporary to_mesh() result that belongs to the calling program.
    let source = if evaluated {
        let graph = R::context()
            .and_then(|c| c.call("evaluated_depsgraph_get", &[]))
            .map_err(failed)?;
        ob.call("evaluated_get", &[graph]).map_err(failed)?
    } else {
        ob
    };
    read(source).map_err(failed)
}
