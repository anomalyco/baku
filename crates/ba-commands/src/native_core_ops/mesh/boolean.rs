//! mesh.boolean: exact CSG of closed solids into a new object (`operation`, `base`,
//! `cutters`), or voxel CSG and smooth blends in place (`a`, `b`, `op`).

mod csg;
pub(crate) mod metrics;

use super::remesh::shared::{
    Operand, commit_result, editable_target, internal_error, nonnegative_mm, on_gpu, params_map,
    positive_mm, read_operand, readable_operand, required_object_name, response, response_with,
    scene_mm_per_bu, state_error, validate_result, validation, voxel_mm,
};
use crate::native_core_ops::{NativeCommandContext, NativeRegistry};
use ba_core::dom::Handle;
use ba_core::engine_abi::CommandError;
use ba_remesh_gpu::Op;
use serde_json::{Map, Value};

const CMD: &str = "mesh.boolean";

type Slots = Vec<Option<Handle>>;

/// Combine the two operands' material slots. Slots already on the target keep their indices;
/// new slots from the second operand are appended (or matched to an existing slot with the same
/// material). The returned vectors map each operand's material indices into the combined list.
fn combine_slots(a: &[Option<Handle>], b: &[Option<Handle>]) -> (Slots, Vec<usize>, Vec<usize>) {
    let mut combined = a.to_vec();
    let map_a = if a.is_empty() {
        vec![0]
    } else {
        (0..a.len()).collect()
    };
    let map_b;
    if b.is_empty() {
        if combined.is_empty() {
            map_b = vec![0];
        } else {
            let index = if let Some(index) = combined.iter().position(Option::is_none) {
                index
            } else {
                combined.push(None);
                combined.len() - 1
            };
            map_b = vec![index];
        }
    } else {
        if a.is_empty() {
            combined.push(None);
        }
        let mut mapped = Vec::with_capacity(b.len());
        for slot in b {
            let index = if let Some(index) = combined.iter().position(|other| other == slot) {
                index
            } else {
                combined.push(*slot);
                combined.len() - 1
            };
            mapped.push(index);
        }
        map_b = mapped;
    }
    let appended = combined[a.len()..].to_vec();
    (appended, map_a, map_b)
}

fn remap_materials(mesh: &mut ba_remesh_gpu::Mesh, map: &[usize]) -> Result<(), CommandError> {
    if mesh.triangles.is_empty() {
        return Ok(());
    }
    let slot = |mapped: usize| {
        u32::try_from(mapped).map_err(|_| internal_error(CMD, "material slot index overflow"))
    };
    if mesh.materials.is_empty() {
        let material = slot(map.first().copied().unwrap_or(0))?;
        mesh.materials = vec![material; mesh.triangles.len()];
        return Ok(());
    }
    for material in &mut mesh.materials {
        let mapped = map.get(*material as usize).copied().ok_or_else(|| {
            internal_error(CMD, format!("material index {} out of range", *material))
        })?;
        *material = slot(mapped)?;
    }
    Ok(())
}

fn validated(operand: &Operand, name: &str) -> Result<(), CommandError> {
    operand.mesh.validate().map_err(|error| {
        validation(
            CMD,
            format!("input mesh '{name}' failed validation: {error}"),
        )
    })
}

fn handle_boolean(
    ctx: &mut NativeCommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    if params.get("base").is_some() {
        return csg::handle(ctx, params);
    }
    let map = params_map(params, CMD)?;
    let a_name = required_object_name(map, "a", CMD)?;
    let b_name = required_object_name(map, "b", CMD)?;
    let op = match map.get("op") {
        Some(Value::String(op)) => match op.as_str() {
            "union" => Op::Union,
            "difference" => Op::Difference,
            "intersect" => Op::Intersect,
            "smooth_union" => Op::SmoothUnion,
            "smooth_difference" => Op::SmoothDifference,
            other => {
                return Err(
                    validation(CMD, format!("unknown boolean op '{other}'")).with_hint(
                        "Use union, difference, intersect, smooth_union or smooth_difference.",
                    ),
                );
            }
        },
        Some(other) => {
            return Err(validation(
                CMD,
                format!("'op' must be a string, got {other}"),
            ));
        }
        None => return Err(validation(CMD, "'op' is required")),
    };
    let voxel_size = voxel_mm(
        positive_mm(map, "voxel_size_mm", Some(1.0), CMD)?,
        "voxel_size_mm",
        CMD,
    )?;
    let smooth_radius = voxel_mm(
        nonnegative_mm(map, "smooth_radius_mm", 2.0, CMD)?,
        "smooth_radius_mm",
        CMD,
    )?;

    let mm_per_bu = scene_mm_per_bu(ctx.engine, CMD)?;
    let (a_ob, a_mesh) = editable_target(ctx.engine, &a_name, CMD)?;
    let (b_ob, b_mesh) = readable_operand(ctx.engine, &b_name, CMD)?;
    let mut a = read_operand(ctx.engine, a_ob, a_mesh, &a_name, mm_per_bu, true, CMD)?;
    let mut b = read_operand(ctx.engine, b_ob, b_mesh, &b_name, mm_per_bu, true, CMD)?;

    let a_empty = a.mesh.triangles.is_empty();
    let b_empty = b.mesh.triangles.is_empty();
    if b_empty && op != Op::Intersect {
        return Ok(response(
            &a_name,
            a.mesh.positions.len(),
            a.mesh.triangles.len(),
        ));
    }

    // The first operand's UV map keeps its name; without one, the second operand's does.
    let uv_name = a
        .uv_name
        .clone()
        .or_else(|| b.uv_name.clone())
        .unwrap_or_else(|| "UVMap".to_string());
    let union = matches!(op, Op::Union | Op::SmoothUnion);
    let mut append_slots = Slots::new();
    let mut slot = Map::new();
    let result = if a_empty && b_empty {
        ba_remesh_gpu::Mesh::default()
    } else if a_empty && union {
        // The union with nothing is the second operand, under its own materials.
        let (appended, _, map_b) = if a.slots.is_empty() {
            (
                b.slots.clone(),
                Vec::new(),
                (0..b.slots.len().max(1)).collect(),
            )
        } else {
            combine_slots(&a.slots, &b.slots)
        };
        remap_materials(&mut b.mesh, &map_b)?;
        append_slots = appended;
        b.mesh
    } else if a_empty || b_empty {
        ba_remesh_gpu::Mesh::default()
    } else {
        let (appended, map_a, map_b) = combine_slots(&a.slots, &b.slots);
        remap_materials(&mut a.mesh, &map_a)?;
        remap_materials(&mut b.mesh, &map_b)?;
        validated(&a, &a_name)?;
        validated(&b, &b_name)?;
        append_slots = appended;
        let settings = ba_remesh_gpu::Settings {
            voxel_size,
            mode: ba_remesh_gpu::Mode::DualContour,
            smooth_radius,
            transfer_attributes: true,
            ..Default::default()
        };
        // Both solids are sampled on the compute device; there is no host fallback.
        let (result, taken) = on_gpu(ctx.config, CMD, "boolean", |device| {
            ba_remesh_gpu::boolean(
                &device.device,
                &device.queue,
                &a.mesh,
                &b.mesh,
                op,
                settings,
            )
            .map_err(|error| state_error(CMD, format!("GPU boolean failed: {error}")))
        })?;
        slot = taken;
        result
    };

    let slot_count = a.slots.len() + append_slots.len();
    validate_result(&result, slot_count, CMD)?;
    let (vertices, triangles) = commit_result(
        ctx.engine,
        &a_name,
        &a,
        &result,
        &append_slots,
        &uv_name,
        CMD,
    )?;
    Ok(response_with(&a_name, vertices, triangles, slot))
}

pub fn register(reg: &mut NativeRegistry) {
    reg.register(CMD, handle_boolean);
}

#[cfg(test)]
mod tests {
    use super::super::remesh::shared::probe::{self, Solid};
    use super::*;
    use crate::native_core_ops::geom::{author, capture};
    use crate::native_core_ops::testkit::Harness;
    use ba_core::dom::Kind;
    use ba_core::dom::mesh::MeshGeometry;
    use ba_core::engine_abi::ErrorCode;
    use serde_json::json;
    use std::f64::consts::PI;

    /// Two cubes with half-size 1, the second moved half an edge along X.
    fn two_cubes() -> Harness {
        let mut h = Harness::empty();
        probe::add(&mut h, "A", &author::cube(1.0));
        probe::add(&mut h, "B", &author::cube(1.0));
        author::set_location(&mut h.engine, "B", [1.0, 0.0, 0.0]).unwrap();
        h
    }

    /// The result object must be the solid the result describes: closed, wound outwards and
    /// at the reported volume.
    fn created(h: &Harness, result: &Value) -> Solid {
        let name = result["object"].as_str().expect("object name");
        let solid = probe::solid(h, name);
        assert!(solid.closed(), "{name} is not closed");
        assert_eq!(result["watertight"], true);
        assert_eq!(result["boundary_edges"], 0);
        assert_eq!(result["non_manifold_edges"], 0);
        assert_eq!(result["triangles"], solid.triangles.len());
        assert_eq!(result["vertices"], solid.positions.len());
        let volume = result["signed_volume"].as_f64().unwrap();
        assert!(volume > 0.0, "inward winding: {volume}");
        assert!((solid.volume() - volume).abs() < 1e-9);
        let (min, max) = solid.bounds();
        assert_eq!(result["bbox"]["min"], json!(min));
        assert_eq!(result["bbox"]["max"], json!(max));
        solid
    }

    #[test]
    fn offset_cubes_have_analytic_volumes() {
        for (operation, volume, min, max) in [
            ("union", 12.0, [-1.0, -1.0, -1.0], [2.0, 1.0, 1.0]),
            ("difference", 4.0, [-1.0, -1.0, -1.0], [0.0, 1.0, 1.0]),
            ("intersect", 4.0, [0.0, -1.0, -1.0], [1.0, 1.0, 1.0]),
        ] {
            let mut h = two_cubes();
            let result = h.ok(
                "mesh.boolean",
                json!({"operation": operation, "base": "A", "cutters": "B"}),
            );
            assert_eq!(result["object"], "Boolean");
            let solid = created(&h, &result);
            assert!(
                (solid.volume() - volume).abs() < 1e-6,
                "{operation}: {}",
                solid.volume()
            );
            assert_eq!(solid.bounds(), (min, max), "{operation}");
            assert_eq!(result["connected_components"], 1);
            assert_eq!(result["genus"], 0);
            // The operands are kept as they were.
            for name in ["A", "B"] {
                let kept = author::read_mesh(&h.engine, name).unwrap();
                assert_eq!(kept.positions, author::cube(1.0).positions);
                assert_eq!(
                    author::polygons(&kept),
                    author::polygons(&author::cube(1.0))
                );
            }
            assert!(h.state.dirty);
        }
    }

    #[test]
    fn a_sphere_is_cut_out_of_a_cube() {
        let mut h = Harness::factory();
        probe::add(&mut h, "Ball", &author::uv_sphere(1.0, 32, 16));
        author::set_location(&mut h.engine, "Ball", [1.0, 0.0, 0.0]).unwrap();
        let ball = probe::solid(&h, "Ball").volume();
        // A faceted sphere is a little smaller than the round one.
        assert!(ball < 4.0 / 3.0 * PI && ball > 0.97 * 4.0 / 3.0 * PI);

        let mesh = h.ok(
            "mesh.boolean",
            json!({"operation": "difference", "base": "Cube", "cutters": ["Ball"], "name": "Cut"}),
        );
        assert_eq!(mesh["object"], "Cut");
        // The plane x = 1 halves the ball, whose facets mirror across it.
        let volume = created(&h, &mesh).volume();
        assert!((volume - (8.0 - ball / 2.0)).abs() < 1e-5, "{volume}");

        let primitive = h.ok(
            "mesh.boolean",
            json!({"operation": "difference", "base": "Cube", "cutters":
                {"type": "sphere", "radius": 1.0, "center": [1.0, 0.0, 0.0]}}),
        );
        let volume = created(&h, &primitive).volume();
        assert!((volume - (8.0 - ball / 2.0)).abs() < 1e-5, "{volume}");
        assert!(volume > 8.0 - 2.0 / 3.0 * PI && volume < 8.0 - 0.97 * 2.0 / 3.0 * PI);
    }

    #[test]
    fn primitives_are_operands() {
        let mut h = Harness::factory();
        // A square hole through the cube along Z.
        let hole = h.ok(
            "mesh.boolean",
            json!({"operation": "difference", "base": "Cube", "cutters":
                {"type": "box", "size": [1.0, 1.0, 4.0]}, "name": "Holed"}),
        );
        assert!((created(&h, &hole).volume() - 6.0).abs() < 1e-6);
        assert_eq!(hole["genus"], 1);

        // A cylinder standing on the cube's centre adds the prism above the top face.
        let segments = 48.0;
        let disc = 0.5 * segments * 0.4 * 0.4 * (2.0 * PI / segments).sin();
        let tower = h.ok(
            "mesh.boolean",
            json!({"operation": "union", "base": "Cube", "cutters": [
                {"type": "cylinder", "radius": 0.4, "height": 2.0, "segments": 48,
                 "center": [0.0, 0.0, 1.0]}]}),
        );
        let solid = created(&h, &tower);
        assert!(
            (solid.volume() - (8.0 + disc)).abs() < 1e-5,
            "{}",
            solid.volume()
        );
        assert_eq!(solid.bounds().1[2], 2.0);

        // Primitives alone: a box rounded by a sphere.
        let rounded = h.ok(
            "mesh.boolean",
            json!({"operation": "intersect", "base": {"type": "box", "size": [1.0, 1.0, 1.0]},
                "cutters": {"type": "sphere", "radius": 0.7, "segments": 48, "rings": 24},
                "name": "RoundedCube"}),
        );
        assert_eq!(rounded["object"], "RoundedCube");
        let solid = created(&h, &rounded);
        assert!(
            solid.volume() < 1.0 && solid.volume() > 0.9,
            "{}",
            solid.volume()
        );
        let (far, near) = solid.radii([0.0; 3]);
        assert!(far <= 0.7 + 1e-6 && near >= 0.5 - 1e-6, "{near}..{far}");
    }

    #[test]
    fn many_cutters_are_united_before_they_cut() {
        let mut h = Harness::factory();
        let pin = |x: f64, y: f64| json!({"type": "box", "size": [0.25, 0.25, 4.0], "center": [x, y, 0.0]});
        // Two pins overlap; the last one misses the cube.
        let cutters = json!([
            pin(-0.5, -0.5),
            pin(0.5, -0.5),
            pin(-0.5, 0.5),
            pin(0.5, 0.5),
            pin(0.625, 0.5),
            pin(5.0, 0.0)
        ]);
        let cut = h.ok(
            "mesh.boolean",
            json!({"operation": "difference", "base": "Cube", "cutters": cutters}),
        );
        let removed = 2.0 * 0.25 * (4.0 * 0.25 + 0.125);
        assert!((created(&h, &cut).volume() - (8.0 - removed)).abs() < 1e-6);
        assert_eq!(cut["genus"], 4);

        let joined = h.ok(
            "mesh.boolean",
            json!({"operation": "union", "base": "Cube", "cutters": cutters}),
        );
        let added = 2.0 * 0.25 * (4.0 * 0.25 + 0.125) + 4.0 * 0.0625;
        assert!((created(&h, &joined).volume() - (8.0 + added)).abs() < 1e-6);
        assert_eq!(joined["connected_components"], 2);

        // Only what every operand shares survives an intersection.
        let common = h.ok(
            "mesh.boolean",
            json!({"operation": "intersect", "base": "Cube", "cutters": [pin(0.5, 0.5), pin(0.625, 0.5)]}),
        );
        assert!((created(&h, &common).volume() - 2.0 * 0.25 * 0.125).abs() < 1e-6);
    }

    #[test]
    fn operands_are_read_in_world_space() {
        let mut h = Harness::factory();
        author::set_transform(
            &mut h.engine,
            "Cube",
            Some([5.0, -1.0, 2.0]),
            Some([0.0, 0.0, PI / 2.0]),
            Some([2.0, 1.0, -0.5]),
        )
        .unwrap();
        let before = probe::solid(&h, "Cube");
        assert!((before.volume() - 8.0).abs() < 1e-9);
        // The mirrored, turned cube spans x 4..6, y -3..1, z 1.5..2.5.
        let result = h.ok(
            "mesh.boolean",
            json!({"operation": "difference", "base": "Cube", "cutters":
                {"type": "box", "size": [1.0, 10.0, 10.0], "center": [5.5, 0.0, 2.0]}}),
        );
        let solid = created(&h, &result);
        assert!((solid.volume() - 4.0).abs() < 1e-5, "{}", solid.volume());
        let (min, max) = solid.bounds();
        for (got, want) in min.iter().chain(&max).zip([4.0, -3.0, 1.5, 5.0, 1.0, 2.5]) {
            assert!((got - want).abs() < 1e-6, "{min:?} {max:?}");
        }
        // The new object carries the world-space solid without a transform of its own.
        let object = capture::object(&h.engine, "Boolean").unwrap();
        assert_eq!(object.location, [0.0; 3]);
        assert_eq!(object.scale, [1.0; 3]);
    }

    #[test]
    fn nothing_in_common_gives_no_object() {
        let mut h = Harness::factory();
        let before = h.engine.exact_save().to_vec();
        let result = h.ok(
            "mesh.boolean",
            json!({"operation": "intersect", "base": "Cube", "cutters":
                {"type": "sphere", "radius": 0.5, "center": [9.0, 0.0, 0.0]}}),
        );
        assert_eq!(
            result,
            json!({"object": null, "vertices": 0, "triangles": 0, "watertight": false,
                "boundary_edges": 0, "non_manifold_edges": 0, "connected_components": 0,
                "genus": null, "signed_volume": 0.0, "bbox": null})
        );
        assert_eq!(h.engine.exact_save(), before.as_slice());

        // A cutter that misses leaves a copy of the base.
        let copy = h.ok(
            "mesh.boolean",
            json!({"operation": "difference", "base": "Cube", "cutters":
                {"type": "sphere", "radius": 0.5, "center": [9.0, 0.0, 0.0]}}),
        );
        assert!((created(&h, &copy).volume() - 8.0).abs() < 1e-9);
        assert_eq!(copy["triangles"], 12);
    }

    #[test]
    fn result_names_are_unique() {
        let mut h = two_cubes();
        let call = |h: &mut Harness, name: Option<&str>| {
            let mut params = json!({"operation": "union", "base": "A", "cutters": "B"});
            if let Some(name) = name {
                params["name"] = json!(name);
            }
            h.ok("mesh.boolean", params)["object"].clone()
        };
        assert_eq!(call(&mut h, None), "Boolean");
        assert_eq!(call(&mut h, None), "Boolean.001");
        assert_eq!(call(&mut h, Some("Joined")), "Joined");
        // An operand's name is taken too.
        assert_eq!(call(&mut h, Some("A")), "A.001");
        assert_eq!(h.engine.items(Kind::Object).len(), 6);
        // A result is a solid like any other.
        let again = h.ok(
            "mesh.boolean",
            json!({"operation": "intersect", "base": "Joined", "cutters": "A"}),
        );
        assert!((created(&h, &again).volume() - 8.0).abs() < 1e-6);
    }

    #[test]
    fn solids_must_be_closed_and_outward() {
        let mut h = two_cubes();
        let mut open = author::polygons(&author::cube(1.0));
        open.pop();
        probe::add(
            &mut h,
            "Open",
            &author::from_polygons(&author::cube(1.0).positions, &open),
        );
        let inward: Vec<Vec<u32>> = author::polygons(&author::cube(1.0))
            .into_iter()
            .map(|face| face.into_iter().rev().collect())
            .collect();
        probe::add(
            &mut h,
            "Inward",
            &author::from_polygons(&author::cube(1.0).positions, &inward),
        );
        probe::add(&mut h, "Empty", &author::from_polygons(&[[0.0; 3]], &[]));
        let before = h.engine.exact_save().to_vec();
        let dirty = h.state.dirty;

        for (base, cutters, message) in [
            (
                json!("Open"),
                json!("A"),
                "Use closed, consistently wound solids",
            ),
            (
                json!("A"),
                json!(["B", "Open"]),
                "Use closed, consistently wound solids",
            ),
            (
                json!("Inward"),
                json!("A"),
                "outward facing normals and positive volume",
            ),
            (json!("Nope"), json!("A"), "Unknown object: Nope"),
            (
                json!("A"),
                json!("Empty"),
                "Empty: expected a nonempty finite triangle mesh",
            ),
        ] {
            let error = h.err(
                "mesh.boolean",
                json!({"operation": "difference", "base": base, "cutters": cutters}),
            );
            assert_eq!(error.code, ErrorCode::ValidationError, "{}", error.message);
            assert!(error.message.contains(message), "{}", error.message);
            assert_eq!(h.engine.exact_save(), before.as_slice());
            assert_eq!(h.state.dirty, dirty);
        }
    }

    #[test]
    fn requests_are_checked() {
        let mut h = Harness::factory();
        let before = h.engine.exact_save().to_vec();
        let error = h.err(
            "mesh.boolean",
            json!({"operation": "union", "base": "Cube", "cutters": "Camera"}),
        );
        assert_eq!(error.code, ErrorCode::ValidationError);
        assert_eq!(
            error.message,
            "Camera: Expected a mesh or collection instance"
        );
        for params in [
            json!({"operation": "xor", "base": "Cube", "cutters": "Cube"}),
            json!({"operation": "union", "base": "Cube"}),
            json!({"operation": "union", "base": "Cube", "cutters": []}),
            json!({"operation": "union", "base": "Cube", "cutters": {"type": "cone", "radius": 1.0}}),
            json!({"operation": "union", "base": "Cube", "cutters": {"type": "sphere", "radius": -1.0}}),
            json!({"operation": "union", "base": "Cube", "cutters": {"type": "sphere", "radius": 1.0, "rings": 1}}),
            json!({"operation": "union", "base": "Cube", "cutters": {"type": "box", "size": [1.0, 0.0, 1.0]}}),
            json!({"operation": "union", "base": "Cube", "cutters": "Cube", "name": ""}),
            json!({"operation": "union", "base": "Cube", "cutters": "Cube", "a": "Cube"}),
            json!({"a": "Cube", "b": "Cube"}),
            json!({"a": "Cube", "b": "Cube", "op": "xor"}),
            json!({"a": "Cube", "b": "Cube", "op": "union", "voxel_size_mm": 0.0}),
            json!({"a": "Cube", "b": "Cube", "op": "union", "name": "Joined"}),
        ] {
            let error = h.err("mesh.boolean", params.clone());
            assert_eq!(error.code, ErrorCode::ValidationError, "{params}");
        }
        // Past the schema, the handler refuses the same requests itself.
        for (params, message) in [
            (
                json!({"operation": "xor", "base": "Cube", "cutters": "Cube"}),
                "expected union, difference or intersect",
            ),
            (
                json!({"operation": "union", "base": "Cube", "cutters": []}),
                "expected 1..4096 cutters",
            ),
            (
                json!({"operation": "union", "base": "Cube", "cutters": {"type": "cone"}}),
                "expected a mesh name, sphere, box or cylinder",
            ),
            (
                json!({"operation": "union", "base": "Cube", "cutters": {"type": "sphere", "radius": 0.0}}),
                "expected positive radius",
            ),
            (
                json!({"operation": "union", "base": "Cube", "cutters": {"type": "sphere", "radius": 1.0, "segments": 2}}),
                "segments must be 3..2048",
            ),
            (
                json!({"operation": "union", "base": "Cube", "cutters": {"type": "box", "size": [1.0, 1.0]}}),
                "'size' must be [x, y, z]",
            ),
            (
                json!({"operation": "union", "base": "Cube", "cutters": {"type": "sphere", "radius": 1.0, "segments": 2048, "rings": 1024}}),
                "at most 2000000 input triangles",
            ),
            (
                json!({"operation": "union", "base": "Cube", "cutters": "Cube", "name": " "}),
                "expected a name of 1..63 bytes without NUL",
            ),
            (json!({"a": "Cube", "b": "Cube"}), "'op' is required"),
            (
                json!({"a": "Cube", "b": "Cube", "op": "xor"}),
                "unknown boolean op 'xor'",
            ),
            (
                json!({"a": "", "b": "Cube", "op": "union"}),
                "'a' is required and must be a non-empty object name",
            ),
            (
                json!({"a": "Cube", "b": "Cube", "op": "union", "voxel_size_mm": 0.0}),
                "'voxel_size_mm' must be greater than 0 mm",
            ),
            (
                json!({"a": "Cube", "b": "Cube", "op": "union", "smooth_radius_mm": -1.0}),
                "'smooth_radius_mm' must be at least 0 mm",
            ),
        ] {
            let error = h
                .reg
                .run(
                    "mesh.boolean",
                    &params,
                    &mut h.engine,
                    &mut h.state,
                    &mut h.config,
                    &h.specs,
                )
                .expect_err("refused");
            assert_eq!(error.code, ErrorCode::ValidationError, "{params}");
            assert!(
                error.message.contains(message),
                "{params}: {}",
                error.message
            );
        }
        assert_eq!(h.engine.exact_save(), before.as_slice());
    }

    /// Runs the voxel form, or checks its refusal where there is no compute device to sample
    /// the solids on: the scene must then be left as it was.
    fn voxel(h: &mut Harness, params: Value) -> Option<Value> {
        probe::own_slots(h);
        if probe::has_gpu() {
            let result = h.ok("mesh.boolean", params);
            // The solids were sampled under one of the session's two GPU slots.
            assert_eq!(result["gpu_slot"]["slots"], 2);
            assert!(result["gpu_wait_ms"].as_f64().unwrap() >= 0.0);
            return Some(result);
        }
        let bytes = h.engine.exact_save().to_vec();
        let error = h.err("mesh.boolean", params);
        assert_eq!(error.code, ErrorCode::InvalidState);
        assert!(
            error
                .message
                .starts_with("mesh.boolean: GPU boolean unavailable: "),
            "{}",
            error.message
        );
        assert_eq!(
            error.fix_hint.as_deref(),
            Some("Ensure a wgpu adapter is available (Metal/Vulkan/DX12).")
        );
        assert_eq!(h.engine.exact_save(), bytes.as_slice());
        None
    }

    /// The first operand must hold the triangles the result counts.
    fn replaced(h: &Harness, result: &Value, name: &str) -> MeshGeometry {
        let mesh = author::read_mesh(&h.engine, name).unwrap();
        assert_eq!(result["object"], name);
        assert_eq!(result["vertices"], mesh.positions.len());
        assert_eq!(result["triangles"], author::polygons(&mesh).len());
        assert!(author::polygons(&mesh).iter().all(|face| face.len() == 3));
        mesh
    }

    #[test]
    fn voxel_operations_replace_the_first_operand() {
        for (op, low, high) in [
            ("union", 11.6, 12.4),
            ("difference", 3.8, 4.2),
            ("intersect", 3.8, 4.2),
            ("smooth_union", 11.6, 13.0),
            ("smooth_difference", 3.0, 4.2),
        ] {
            let mut h = two_cubes();
            let params = json!({"a": "A", "b": "B", "op": op, "voxel_size_mm": 100.0,
                "smooth_radius_mm": 300.0});
            let Some(result) = voxel(&mut h, params) else {
                return;
            };
            replaced(&h, &result, "A");
            let solid = probe::solid(&h, "A");
            assert!(solid.closed(), "{op}");
            let volume = solid.volume();
            assert!(volume > low && volume < high, "{op}: {volume}");
            // The second operand and the object list are untouched.
            assert_eq!(
                author::read_mesh(&h.engine, "B").unwrap().positions,
                author::cube(1.0).positions
            );
            assert_eq!(h.engine.items(Kind::Object).len(), 2);
        }
    }

    /// Gives the object's mesh one material slot per name.
    fn paint(h: &mut Harness, object: &str, materials: &[&str]) {
        let mesh = author::mesh_handle(&h.engine, object).unwrap();
        for name in materials {
            let material = match h.engine.find(Kind::Material, name) {
                Ok(material) => material,
                Err(_) => h.engine.create(Kind::Material, name).unwrap(),
            };
            h.engine.append_material(mesh, material).unwrap();
        }
    }

    fn slot_names(h: &Harness, object: &str) -> Vec<Value> {
        let object = author::object_handle(&h.engine, object).unwrap();
        h.engine
            .material_slots(object)
            .unwrap()
            .into_iter()
            .map(|slot| {
                slot.map_or(Value::Null, |material| {
                    h.engine.get_json(material, "name").unwrap()
                })
            })
            .collect()
    }

    #[test]
    fn voxel_results_keep_both_operands_materials() {
        for (a, b, slots, theirs) in [
            (&["Red"][..], &["Blue"][..], json!(["Red", "Blue"]), 1),
            (
                &["Red", "Blue"][..],
                &["Blue", "Green"][..],
                json!(["Red", "Blue", "Green"]),
                1,
            ),
            (&["Red"][..], &[][..], json!(["Red", null]), 1),
            (&[][..], &["Blue"][..], json!([null, "Blue"]), 1),
            (&[][..], &[][..], json!([]), 0),
        ] {
            let mut h = two_cubes();
            paint(&mut h, "A", a);
            paint(&mut h, "B", b);
            let params = json!({"a": "A", "b": "B", "op": "union", "voxel_size_mm": 100.0});
            let Some(result) = voxel(&mut h, params) else {
                return;
            };
            let mesh = replaced(&h, &result, "A");
            assert_eq!(json!(slot_names(&h, "A")), slots);
            assert_eq!(json!(slot_names(&h, "B")), json!(b));
            // Each side of the joined solid is in the slot its operand's material has now.
            let mut used = [0usize; 2];
            for (face, corners) in author::polygons(&mesh).iter().enumerate() {
                let centre: f32 = corners
                    .iter()
                    .map(|&v| mesh.positions[v as usize][0])
                    .sum::<f32>()
                    / 3.0;
                let slot = mesh.material_indices[face];
                if centre < -0.2 {
                    assert_eq!(slot, 0, "{slots}");
                    used[0] += 1;
                } else if centre > 1.2 {
                    assert_eq!(slot, theirs, "{slots}");
                    used[1] += 1;
                }
            }
            assert!(used[0] > 50 && used[1] > 50, "{used:?}");
        }
    }

    #[test]
    fn voxel_operands_are_read_in_world_space() {
        let mut h = two_cubes();
        author::set_transform(
            &mut h.engine,
            "A",
            Some([0.5, 0.0, 0.0]),
            Some([0.0, 0.0, PI / 2.0]),
            Some([1.0, -1.5, 1.0]),
        )
        .unwrap();
        let placed = capture::object(&h.engine, "A").unwrap();
        // A now spans x -1..2, so it swallows B (x 0..2).
        let params = json!({"a": "A", "b": "B", "op": "difference", "voxel_size_mm": 100.0});
        let Some(result) = voxel(&mut h, params) else {
            return;
        };
        replaced(&h, &result, "A");
        let solid = probe::solid(&h, "A");
        assert!(solid.closed());
        assert!(
            (solid.volume() / 4.0 - 1.0).abs() < 0.05,
            "{}",
            solid.volume()
        );
        let (min, max) = solid.bounds();
        for (got, want) in min
            .iter()
            .chain(&max)
            .zip([-1.0, -1.0, -1.0, 0.0, 1.0, 1.0])
        {
            assert!((got - want).abs() < 0.05, "{min:?} {max:?}");
        }
        assert_eq!(
            capture::object(&h.engine, "A").unwrap().matrix_world,
            placed.matrix_world
        );
    }

    #[test]
    fn an_operand_without_faces_needs_no_sampling() {
        let scene = || {
            let mut h = two_cubes();
            probe::add(&mut h, "Empty", &author::from_polygons(&[[0.0; 3]], &[]));
            probe::add(&mut h, "Void", &author::from_polygons(&[], &[]));
            author::set_transform(
                &mut h.engine,
                "Empty",
                Some([0.0, 0.0, 7.0]),
                None,
                Some([2.0; 3]),
            )
            .unwrap();
            paint(&mut h, "B", &["Blue"]);
            h
        };
        let call = |h: &mut Harness, a: &str, b: &str, op: &str| {
            h.ok("mesh.boolean", json!({"a": a, "b": b, "op": op}))
        };

        // Nothing to add or remove: the first operand is not even rewritten.
        for op in ["union", "difference", "smooth_union", "smooth_difference"] {
            let mut h = scene();
            let bytes = h.engine.exact_save().to_vec();
            let result = call(&mut h, "A", "Empty", op);
            assert_eq!(
                result,
                json!({"object": "A", "vertices": 8, "triangles": 12})
            );
            assert_eq!(h.engine.exact_save(), bytes.as_slice());
            let result = call(&mut h, "Empty", "Void", op);
            assert_eq!(
                result,
                json!({"object": "Empty", "vertices": 1, "triangles": 0})
            );
            assert_eq!(h.engine.exact_save(), bytes.as_slice());
        }
        // Nothing in common with nothing, and nothing left of nothing.
        for (a, b, op) in [
            ("A", "Empty", "intersect"),
            ("Empty", "B", "intersect"),
            ("Empty", "B", "difference"),
            ("Empty", "Void", "intersect"),
        ] {
            let mut h = scene();
            let result = call(&mut h, a, b, op);
            assert_eq!(
                result,
                json!({"object": a, "vertices": 0, "triangles": 0}),
                "{a} {op} {b}"
            );
            let mesh = replaced(&h, &result, a);
            assert!(mesh.positions.is_empty() && mesh.corner_verts.is_empty());
            assert!(slot_names(&h, a).is_empty());
        }
        // Joined to nothing, the second operand moves into the first where it stands.
        for op in ["union", "smooth_union"] {
            let mut h = scene();
            let result = call(&mut h, "Empty", "B", op);
            assert_eq!(
                result,
                json!({"object": "Empty", "vertices": 8, "triangles": 12})
            );
            replaced(&h, &result, "Empty");
            let solid = probe::solid(&h, "Empty");
            assert!(solid.closed());
            assert!((solid.volume() - 8.0).abs() < 1e-5);
            let (min, max) = solid.bounds();
            for (got, want) in min.iter().chain(&max).zip([0.0, -1.0, -1.0, 2.0, 1.0, 1.0]) {
                assert!((got - want).abs() < 1e-5, "{min:?} {max:?}");
            }
            assert_eq!(slot_names(&h, "Empty"), ["Blue"]);
            assert_eq!(
                capture::object(&h.engine, "Empty").unwrap().location,
                [0.0, 0.0, 7.0]
            );
        }
    }

    #[test]
    fn voxel_operands_must_be_meshes_of_their_own() {
        let mut h = Harness::factory();
        probe::add(&mut h, "Solo", &author::cube(1.0));
        let mesh = author::mesh_handle(&h.engine, "Cube").unwrap();
        h.engine.create_object("Twin", Some(mesh)).unwrap();
        let bytes = h.engine.exact_save().to_vec();
        for (a, b, code, message) in [
            (
                "Nope",
                "Solo",
                ErrorCode::NotFound,
                "Object 'Nope' not found",
            ),
            (
                "Solo",
                "Nope",
                ErrorCode::NotFound,
                "Object 'Nope' not found",
            ),
            (
                "Camera",
                "Solo",
                ErrorCode::InvalidState,
                "mesh.boolean: Object 'Camera' is a CAMERA object, not a mesh",
            ),
            (
                "Solo",
                "Light",
                ErrorCode::InvalidState,
                "mesh.boolean: Object 'Light' is a LIGHT object, not a mesh",
            ),
            (
                "Cube",
                "Solo",
                ErrorCode::InvalidState,
                "mesh.boolean: make the target mesh single-user before replacing geometry",
            ),
        ] {
            let error = h.err("mesh.boolean", json!({"a": a, "b": b, "op": "union"}));
            assert_eq!(error.code, code, "{a} {b}");
            assert_eq!(error.message, message);
            assert_eq!(h.engine.exact_save(), bytes.as_slice());
        }
        // A mesh shared with another object may still be read as the second operand.
        if voxel(
            &mut h,
            json!({"a": "Solo", "b": "Twin", "op": "intersect", "voxel_size_mm": 100.0}),
        )
        .is_some()
        {
            assert!((probe::solid(&h, "Solo").volume() / 8.0 - 1.0).abs() < 0.05);
        }
    }

    #[test]
    fn slots_of_both_operands_are_combined() {
        let mut h = Harness::empty();
        let [red, blue, green] = ["Red", "Blue", "Green"]
            .map(|name| Some(h.engine.create(Kind::Material, name).unwrap()));
        // The slots of the first and second operand, then what is appended to the first's
        // table and where each operand's slots end up.
        type Case<'a> = (
            &'a [Option<Handle>],
            &'a [Option<Handle>],
            (Slots, Vec<usize>, Vec<usize>),
        );
        let cases: [Case; 8] = [
            (&[], &[], (vec![], vec![0], vec![0])),
            (&[red], &[], (vec![None], vec![0], vec![1])),
            (&[red, None], &[], (vec![], vec![0, 1], vec![1])),
            (&[], &[blue], (vec![None, blue], vec![0], vec![1])),
            (&[], &[None, blue], (vec![None, blue], vec![0], vec![0, 1])),
            (&[red], &[blue], (vec![blue], vec![0], vec![1])),
            (
                &[red, blue],
                &[blue, green, red],
                (vec![green], vec![0, 1], vec![1, 2, 0]),
            ),
            (&[red], &[None, None], (vec![None], vec![0], vec![1, 1])),
        ];
        for (a, b, combined) in cases {
            assert_eq!(combine_slots(a, b), combined, "{a:?} {b:?}");
        }

        let mut mesh = ba_remesh_gpu::Mesh {
            positions: vec![[0.0; 3]; 3],
            triangles: vec![[0, 1, 2]; 3],
            ..Default::default()
        };
        remap_materials(&mut mesh, &[4]).unwrap();
        assert_eq!(mesh.materials, [4, 4, 4]);
        mesh.materials = vec![0, 2, 1];
        remap_materials(&mut mesh, &[5, 6, 7]).unwrap();
        assert_eq!(mesh.materials, [5, 7, 6]);
        let error = remap_materials(&mut mesh, &[0]).unwrap_err();
        assert_eq!(error.code, ErrorCode::InternalError);
    }

    #[test]
    fn an_empty_slot_is_carried_over_without_any_material() {
        let mut h = two_cubes();
        probe::add(&mut h, "Empty", &author::from_polygons(&[], &[]));
        paint(&mut h, "B", &["Spare"]);
        let mesh = author::mesh_handle(&h.engine, "B").unwrap();
        h.engine.set_material_slot(mesh, 0, None).unwrap();
        let spare = h.engine.find(Kind::Material, "Spare").unwrap();
        h.engine.remove(spare).unwrap();
        assert!(h.engine.items(Kind::Material).is_empty());
        assert_eq!(slot_names(&h, "B"), [Value::Null]);

        let result = h.ok(
            "mesh.boolean",
            json!({"a": "Empty", "b": "B", "op": "union"}),
        );
        let mesh = replaced(&h, &result, "Empty");
        assert_eq!(mesh.material_indices, vec![0; 12]);
        assert_eq!(slot_names(&h, "Empty"), [Value::Null]);
        assert!(h.engine.items(Kind::Material).is_empty());
    }

    #[test]
    fn operands_are_evaluated_surfaces() {
        let mut h = Harness::factory();
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        h.engine
            .create_modifier(cube, "SUBSURF", "Subdivision")
            .unwrap();
        let smooth = probe::solid(&h, "Cube");
        assert!(smooth.closed() && smooth.triangles.len() > 12);
        assert!(smooth.volume() > 2.0 && smooth.volume() < 7.0);
        // Hidden from viewports and renders, the object is still read with its modifiers.
        for flag in ["hide_viewport", "hide_render"] {
            h.engine.set_json(cube, flag, json!(true)).unwrap();
        }
        let hidden = h.engine.exact_save().to_vec();
        let nothing = h.ok(
            "mesh.boolean",
            json!({"operation": "intersect", "base": "Cube", "cutters":
                {"type": "sphere", "radius": 0.5, "center": [9.0, 0.0, 0.0]}}),
        );
        assert_eq!(nothing["object"], Value::Null);
        assert_eq!(h.engine.exact_save(), hidden.as_slice());
        let whole = h.ok(
            "mesh.boolean",
            json!({"operation": "intersect", "base": "Cube", "cutters":
                {"type": "box", "size": [4.0, 4.0, 4.0]}}),
        );
        assert!((created(&h, &whole).volume() - smooth.volume()).abs() < 1e-6);
        let half = h.ok(
            "mesh.boolean",
            json!({"operation": "difference", "base": "Cube", "cutters":
                {"type": "box", "size": [4.0, 4.0, 4.0], "center": [2.0, 0.0, 0.0]}}),
        );
        assert!((created(&h, &half).volume() - smooth.volume() / 2.0).abs() < 1e-5);
        let object = capture::object(&h.engine, "Cube").unwrap();
        assert!(object.hide_viewport && object.hide_render);

        // An empty that instances a collection has no surface of its own to read.
        let group = h.engine.create(Kind::Collection, "Group").unwrap();
        let instance = h.engine.create_object("Instance", None).unwrap();
        h.engine
            .set_ptr(instance, "instance_collection", Some(group))
            .unwrap();
        let bytes = h.engine.exact_save().to_vec();
        let error = h.err(
            "mesh.boolean",
            json!({"operation": "union", "base": "Cube", "cutters": "Instance"}),
        );
        assert_eq!(error.code, ErrorCode::InvalidState);
        assert_eq!(
            error.message,
            "mesh.boolean: collection instance 'Instance' cannot be an operand yet"
        );
        assert!(error.fix_hint.is_some());
        assert_eq!(h.engine.exact_save(), bytes.as_slice());
    }

    #[test]
    fn loose_vertices_do_not_hand_their_weights_to_a_union() {
        let mut h = Harness::empty();
        // Eight vertices without a face, weighted, and a cube of eight other vertices.
        let loose: Vec<[f32; 3]> = (0..8).map(|i| [i as f32, 5.0, 0.0]).collect();
        probe::add(&mut h, "A", &author::from_polygons(&loose, &[]));
        probe::add(&mut h, "B", &author::cube(1.0));
        let a = author::object_handle(&h.engine, "A").unwrap();
        h.engine
            .vertex_group_assign(a, "Grip", &[], &[1.0; 8], 0)
            .unwrap();
        h.engine.idprop_set(a, "tag", json!("kept")).unwrap();
        let mesh = author::mesh_handle(&h.engine, "A").unwrap();
        h.engine.idprop_set(mesh, "source", json!(7)).unwrap();
        let name = h.engine.get_json(mesh, "name").unwrap();
        let meshes = h.engine.items(Kind::Mesh).len();

        let result = h.ok("mesh.boolean", json!({"a": "A", "b": "B", "op": "union"}));
        assert_eq!(
            result,
            json!({"object": "A", "vertices": 8, "triangles": 12})
        );
        // The cube's vertices are not the loose ones: no weight may follow by index.
        let a = author::object_handle(&h.engine, "A").unwrap();
        let mesh = author::mesh_handle(&h.engine, "A").unwrap();
        let read = h.engine.mesh_read(mesh).unwrap();
        assert!(read.weights.iter().all(Vec::is_empty), "{:?}", read.weights);
        assert!(h.engine.mesh_vertex_group_names(a).unwrap().is_empty());
        // The mesh is still the object's own, under its name and with its properties.
        assert_eq!(h.engine.get_json(mesh, "name").unwrap(), name);
        assert_eq!(h.engine.idprop_get(mesh, "source").unwrap(), json!(7));
        assert_eq!(h.engine.idprop_get(a, "tag").unwrap(), json!("kept"));
        assert_eq!(h.engine.items(Kind::Mesh).len(), meshes);
        assert!((probe::solid(&h, "A").volume() - 8.0).abs() < 1e-5);
    }

    #[test]
    fn slots_linked_to_the_object_keep_their_materials() {
        let mut h = Harness::empty();
        probe::add(&mut h, "A", &author::from_polygons(&[], &[]));
        probe::add(&mut h, "B", &author::cube(1.0));
        paint(&mut h, "B", &["Red", "Blue"]);
        let mut blue = author::cube(1.0);
        blue.material_indices = vec![1; 6];
        author::replace_mesh(&mut h.engine, "B", &blue).unwrap();
        paint(&mut h, "A", &["Red", "Green"]);
        probe::link_slots_to_object(&mut h, "A");

        // Blue is new to A and goes after the two slots A shows, not into its empty mesh table.
        let result = h.ok("mesh.boolean", json!({"a": "A", "b": "B", "op": "union"}));
        let mesh = replaced(&h, &result, "A");
        assert_eq!(slot_names(&h, "A"), ["Red", "Green", "Blue"]);
        assert_eq!(probe::object_linked(&h, "A"), [true, true, false]);
        assert_eq!(mesh.material_indices, vec![2; 12]);
        assert_eq!(slot_names(&h, "B"), ["Red", "Blue"]);
    }

    #[test]
    fn a_uv_map_taken_from_the_second_operand_keeps_its_name() {
        let mut h = Harness::empty();
        probe::add(&mut h, "A", &author::from_polygons(&[], &[]));
        probe::add(&mut h, "B", &author::cube(1.0));
        let mesh = author::mesh_handle(&h.engine, "B").unwrap();
        let uvs: Vec<f32> = (0..48).map(|i| i as f32 / 48.0).collect();
        h.engine
            .foreach_set_floats(mesh, "uv_layers", "BakeUV.uv", &uvs)
            .unwrap();
        assert_eq!(probe::uv_maps(&h, "B"), ["BakeUV"]);

        let result = h.ok("mesh.boolean", json!({"a": "A", "b": "B", "op": "union"}));
        let mesh = replaced(&h, &result, "A");
        assert_eq!(probe::uv_maps(&h, "A"), ["BakeUV"]);
        assert_eq!(mesh.uvs.len(), 36);
        // Every corner keeps the coordinates B gave its vertex's corner.
        assert!(
            mesh.uvs
                .iter()
                .all(|uv| uvs.chunks(2).any(|pair| pair == uv))
        );
        assert_eq!(probe::uv_maps(&h, "B"), ["BakeUV"]);
    }

    #[test]
    fn a_result_name_is_checked_before_anything_is_solved() {
        let mut h = Harness::factory();
        let bytes = h.engine.exact_save().to_vec();
        let long = "n".repeat(64);
        for name in ["   ", long.as_str(), "a\0b"] {
            // Nothing in common, everything in common: the name is refused either way.
            for center in [9.0, 0.0] {
                let error = h.err(
                    "mesh.boolean",
                    json!({"operation": "intersect", "base": "Cube", "name": name, "cutters":
                        {"type": "sphere", "radius": 0.5, "center": [center, 0.0, 0.0]}}),
                );
                assert_eq!(error.code, ErrorCode::ValidationError, "{name:?}");
                assert_eq!(error.message, "expected a name of 1..63 bytes without NUL");
            }
            // Before an operand is even looked up.
            let error = h.err(
                "mesh.boolean",
                json!({"operation": "union", "base": "Nope", "cutters": "Nope", "name": name}),
            );
            assert_eq!(error.message, "expected a name of 1..63 bytes without NUL");
        }
        assert_eq!(h.engine.exact_save(), bytes.as_slice());
    }

    #[test]
    fn primitives_must_fit_mesh_precision() {
        let mut h = Harness::factory();
        let bytes = h.engine.exact_save().to_vec();
        for cutter in [
            json!({"type": "sphere", "radius": 3e38, "center": [3e38, 0.0, 0.0]}),
            json!({"type": "sphere", "radius": 1e39}),
            json!({"type": "box", "size": [3e38, 1.0, 1.0], "center": [-3e38, 0.0, 0.0]}),
            json!({"type": "box", "size": [1.0, 1.0, 1e300]}),
            json!({"type": "cylinder", "radius": 1.0, "height": 3e38, "center": [0.0, 0.0, 2e38]}),
            json!({"type": "cylinder", "radius": 2e38, "height": 1.0, "center": [0.0, 2e38, 0.0]}),
            json!({"type": "sphere", "radius": 1.0, "center": [0.0, 1e300, 0.0]}),
        ] {
            let error = h.err(
                "mesh.boolean",
                json!({"operation": "union", "base": "Cube", "cutters": cutter}),
            );
            assert_eq!(error.code, ErrorCode::ValidationError, "{cutter}");
            assert!(
                error.message == "mesh.boolean: coordinate exceeds mesh precision"
                    || error.message == "mesh.boolean: expected positive radius",
                "{cutter}: {}",
                error.message
            );
        }
        // Too small to have a volume in single precision.
        let error = h.err(
            "mesh.boolean",
            json!({"operation": "union", "base": "Cube", "cutters":
                {"type": "sphere", "radius": 1e-46}}),
        );
        assert_eq!(error.code, ErrorCode::ValidationError, "{}", error.message);
        assert_eq!(h.engine.exact_save(), bytes.as_slice());

        // Counts may arrive as integral floats; fractions and negatives are refused.
        let run = |h: &mut Harness, segments: Value| {
            let params = json!({"operation": "intersect", "base": "Cube", "cutters":
                {"type": "cylinder", "radius": 0.5, "height": 4.0, "segments": segments}});
            h.reg.run(
                "mesh.boolean",
                &params,
                &mut h.engine,
                &mut h.state,
                &mut h.config,
                &h.specs,
            )
        };
        let prism = run(&mut h, json!(6.0)).unwrap();
        assert!((prism["signed_volume"].as_f64().unwrap() - 3.0 * 0.25 * 3f64.sqrt()).abs() < 1e-5);
        for segments in [json!(6.5), json!(-6), json!(1e30), json!("6")] {
            let error = run(&mut h, segments.clone()).unwrap_err();
            assert_eq!(error.code, ErrorCode::ValidationError, "{segments}");
            assert_eq!(error.message, "mesh.boolean: segments must be 3..2048");
        }
    }
}
