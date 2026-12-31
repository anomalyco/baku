//! mesh.decimate: quadric edge collapse of a mesh object down to a triangle budget.

use super::remesh::shared::{
    commit_result, editable_target, optional_bool, optional_number, params_map, read_operand,
    required_object_name, response, scene_mm_per_bu, state_error, validate_result, validation,
};
use crate::native_core_ops::support::i64_param;
use crate::native_core_ops::{NativeCommandContext, NativeRegistry};
use ba_core::engine_abi::CommandError;
use serde_json::Value;

const CMD: &str = "mesh.decimate";

fn handle_decimate(
    ctx: &mut NativeCommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    let map = params_map(params, CMD)?;
    let name = required_object_name(map, "object", CMD)?;
    let ratio = optional_number(map, "ratio", None, CMD)?;
    let target_tris = match map.get("target_tris") {
        None | Some(Value::Null) => None,
        Some(Value::Number(_)) => {
            let value = i64_param(params, "target_tris")
                .and_then(|value| u64::try_from(value).ok())
                .ok_or_else(|| validation(CMD, "'target_tris' must be a positive integer"))?;
            if value == 0 {
                return Err(validation(CMD, "'target_tris' must be at least 1"));
            }
            Some(value)
        }
        Some(other) => {
            return Err(validation(
                CMD,
                format!("'target_tris' must be a positive integer, got {other}"),
            ));
        }
    };
    match (ratio, target_tris) {
        (Some(_), Some(_)) => {
            return Err(validation(
                CMD,
                "Provide either ratio or target_tris, not both",
            ));
        }
        (None, None) => {
            return Err(validation(CMD, "Provide either ratio or target_tris"));
        }
        (Some(ratio), None) => {
            if !ratio.is_finite() || ratio <= 0.0 || ratio > 1.0 {
                return Err(validation(CMD, "'ratio' must be in (0, 1]"));
            }
        }
        (None, Some(_)) => {}
    }
    let preserve_uv_seams = optional_bool(map, "preserve_uv_seams", true, CMD)?;
    let preserve_boundaries = optional_bool(map, "preserve_boundaries", true, CMD)?;
    let preserve_sharp = optional_bool(map, "preserve_sharp", true, CMD)?;

    let mm_per_bu = scene_mm_per_bu(ctx.engine, CMD)?;
    let (object, mesh) = editable_target(ctx.engine, &name, CMD)?;
    let input = read_operand(ctx.engine, object, mesh, &name, mm_per_bu, false, CMD)?;
    input.mesh.validate().map_err(|error| {
        validation(
            CMD,
            format!("input mesh '{name}' failed validation: {error}"),
        )
    })?;
    let input_tris = input.mesh.triangles.len();
    let target = match (ratio, target_tris) {
        (Some(ratio), _) => {
            let requested = ((input_tris as f64 * ratio).round() as usize).max(1);
            // Interior collapses remove triangles in pairs, so a ratio is rounded to the
            // nearest count a closed or border-preserving mesh can reach.
            if preserve_boundaries
                || ba_core::engine_abi::gpu_hook::remesh::check_closed(&input.mesh).is_ok()
            {
                let remove = input_tris.saturating_sub(requested);
                input_tris.saturating_sub(remove & !1)
            } else {
                requested
            }
        }
        (None, Some(target)) => {
            usize::try_from(target).map_err(|_| validation(CMD, "'target_tris' is too large"))?
        }
        (None, None) => return Err(validation(CMD, "Provide either ratio or target_tris")),
    };
    // A ratio keeps the last legal mesh when constraints stop the reduction early; an
    // explicit target is exact or an error.
    let simplify = if ratio.is_some() {
        ba_core::engine_abi::gpu_hook::remesh::decimate_best_effort
    } else {
        ba_core::engine_abi::gpu_hook::remesh::decimate
    };
    let result = simplify(
        &input.mesh,
        ba_core::engine_abi::gpu_hook::remesh::Decimate {
            target_tris: target,
            preserve_uv_seams,
            preserve_boundaries,
            preserve_sharp,
        },
    )
    .map_err(|error| state_error(CMD, format!("mesh decimation failed: {error}")))?;
    if result.triangles.is_empty() {
        return Err(state_error(
            CMD,
            format!("decimation produced an empty mesh for '{name}'"),
        ));
    }
    if result.triangles.len() == input_tris {
        return Ok(response(&name, input.mesh.positions.len(), input_tris));
    }
    validate_result(&result, input.slots.len(), CMD)?;
    let uv_name = input.uv_name.as_deref().unwrap_or("UVMap");
    let (vertices, triangles) =
        commit_result(ctx.engine, &name, &input, &result, &[], uv_name, CMD)?;
    Ok(response(&name, vertices, triangles))
}

pub fn register(reg: &mut NativeRegistry) {
    reg.register(CMD, handle_decimate);
}

#[cfg(test)]
mod tests {
    use super::super::remesh::shared::probe;
    use crate::native_core_ops::geom::author;
    use crate::native_core_ops::geom::capture;
    use crate::native_core_ops::testkit::Harness;
    use ba_core::dom::Kind;
    use ba_core::dom::mesh::MeshGeometry;
    use ba_core::engine_abi::ErrorCode;
    use serde_json::{Value, json};
    use std::f64::consts::PI;

    /// A unit sphere of 2208 triangles.
    fn ball() -> Harness {
        let mut h = Harness::empty();
        probe::add(&mut h, "Ball", &author::uv_sphere(1.0, 48, 24));
        h
    }

    fn counts(h: &Harness, result: &Value, name: &str) -> usize {
        let mesh = author::read_mesh(&h.engine, name).unwrap();
        assert_eq!(result["object"], name);
        assert_eq!(result["vertices"], mesh.positions.len());
        assert_eq!(result["triangles"], author::polygons(&mesh).len());
        assert!(author::polygons(&mesh).iter().all(|face| face.len() == 3));
        mesh.positions.len()
    }

    #[test]
    fn a_dense_sphere_is_reduced() {
        for (ratio, target, tolerance) in [(0.5, 1104, 0.01), (0.1, 222, 0.05)] {
            let mut h = ball();
            let before = probe::solid(&h, "Ball");
            assert_eq!(before.triangles.len(), 2208);
            let result = h.ok("mesh.decimate", json!({"object": "Ball", "ratio": ratio}));
            assert_eq!(result["triangles"], target, "ratio {ratio}");
            counts(&h, &result, "Ball");
            let after = probe::solid(&h, "Ball");
            assert!(after.closed(), "ratio {ratio}");
            assert_eq!(after.triangles.len(), target);
            // A closed surface of genus 0 has two triangles per vertex, less four.
            assert_eq!(after.positions.len(), target / 2 + 2);
            let distance = after.hausdorff(&before);
            assert!(distance < tolerance, "ratio {ratio}: {distance}");
            let volume = after.volume() / before.volume();
            assert!(
                (volume - 1.0).abs() < 2.0 * tolerance,
                "ratio {ratio}: {volume}"
            );
        }
    }

    #[test]
    fn a_triangle_budget_is_exact() {
        let mut h = ball();
        let before = probe::solid(&h, "Ball");
        let result = h.ok(
            "mesh.decimate",
            json!({"object": "Ball", "target_tris": 500}),
        );
        assert_eq!(result["triangles"], 500);
        assert_eq!(counts(&h, &result, "Ball"), 252);
        let after = probe::solid(&h, "Ball");
        assert!(after.closed());
        assert!(after.hausdorff(&before) < 0.03);
        assert!((after.volume() / before.volume() - 1.0).abs() < 0.03);

        // Collapses on a closed surface remove triangles in pairs, and never add any.
        let bytes = h.engine.exact_save().to_vec();
        for (target, message) in [
            (301, "a closed mesh requires an even triangle target"),
            (502, "target_tris 502 exceeds input triangle count 500"),
        ] {
            let error = h.err(
                "mesh.decimate",
                json!({"object": "Ball", "target_tris": target}),
            );
            assert_eq!(error.code, ErrorCode::InvalidState);
            assert_eq!(
                error.message,
                format!("mesh.decimate: mesh decimation failed: {message}")
            );
            assert_eq!(h.engine.exact_save(), bytes.as_slice());
        }
    }

    #[test]
    fn keeping_everything_changes_nothing() {
        let mut h = ball();
        let bytes = h.engine.exact_save().to_vec();
        for params in [
            json!({"object": "Ball", "ratio": 1.0}),
            json!({"object": "Ball", "target_tris": 2208}),
            // Rounded to the nearest pair of triangles, nothing is left to remove.
            json!({"object": "Ball", "ratio": 0.9997}),
        ] {
            let result = h.ok("mesh.decimate", params);
            assert_eq!(
                result,
                json!({"object": "Ball", "vertices": 1106, "triangles": 2208})
            );
            assert_eq!(h.engine.exact_save(), bytes.as_slice());
        }
        // Quads count as the triangles they split into.
        let mut h = Harness::factory();
        let result = h.ok("mesh.decimate", json!({"object": "Cube", "ratio": 1.0}));
        assert_eq!(
            result,
            json!({"object": "Cube", "vertices": 8, "triangles": 12})
        );
        assert_eq!(
            author::polygons(&author::read_mesh(&h.engine, "Cube").unwrap()).len(),
            6
        );
    }

    /// A bumpy open sheet of `2 * n * n` triangles over the unit square, mapped by its own
    /// XY, the left half in material slot 0 and the right half in slot 1.
    fn sheet(h: &mut Harness, n: u32) {
        let mut positions = Vec::new();
        for j in 0..=n {
            for i in 0..=n {
                let (x, y) = (i as f32 / n as f32, j as f32 / n as f32);
                positions.push([x, y, 0.05 * (x * 7.0).sin() * (y * 5.0).cos()]);
            }
        }
        let mut faces = Vec::new();
        let mut material_indices = Vec::new();
        for j in 0..n {
            for i in 0..n {
                let a = j * (n + 1) + i;
                faces.push(vec![a, a + 1, a + n + 2, a + n + 1]);
                material_indices.push(i32::from(i >= n / 2));
            }
        }
        probe::add(h, "Sheet", &author::from_polygons(&positions, &faces));
        let mesh = author::mesh_handle(&h.engine, "Sheet").unwrap();
        for name in ["Left", "Right"] {
            let material = h.engine.create(Kind::Material, name).unwrap();
            h.engine.append_material(mesh, material).unwrap();
        }
        let mut geometry = author::from_polygons(&positions, &faces);
        geometry.uvs = geometry
            .corner_verts
            .iter()
            .map(|&v| {
                let p = positions[v as usize];
                [p[0], p[1]]
            })
            .collect();
        geometry.material_indices = material_indices;
        author::replace_mesh(&mut h.engine, "Sheet", &geometry).unwrap();
    }

    /// The UV of every corner must still be within `slack` of the XY of its vertex (a
    /// collapse places the vertex and its UV separately), and each side of the sheet must
    /// keep its material.
    fn check_sheet(mesh: &MeshGeometry, slack: f32) {
        assert_eq!(mesh.uvs.len(), mesh.corner_verts.len());
        let mut worst = 0.0f32;
        for (corner, &vertex) in mesh.corner_verts.iter().enumerate() {
            let p = mesh.positions[vertex as usize];
            let uv = mesh.uvs[corner];
            worst = worst.max((uv[0] - p[0]).abs()).max((uv[1] - p[1]).abs());
        }
        assert!(worst < slack, "{worst}");
        for (face, corners) in author::polygons(mesh).iter().enumerate() {
            let centre: f32 = corners
                .iter()
                .map(|&v| mesh.positions[v as usize][0])
                .sum::<f32>()
                / 3.0;
            assert_eq!(
                mesh.material_indices[face],
                i32::from(centre > 0.5),
                "face {face}"
            );
        }
    }

    #[test]
    fn borders_maps_and_materials_survive() {
        let mut h = Harness::empty();
        sheet(&mut h, 24);
        let before = probe::solid(&h, "Sheet");
        assert_eq!(before.triangles.len(), 1152);
        let result = h.ok("mesh.decimate", json!({"object": "Sheet", "ratio": 0.25}));
        assert_eq!(result["triangles"], 288);
        counts(&h, &result, "Sheet");
        let mesh = author::read_mesh(&h.engine, "Sheet").unwrap();
        check_sheet(&mesh, 0.05);
        // Every border vertex stays where it was.
        let rim = |mesh: &MeshGeometry| {
            let mut rim: Vec<[u32; 3]> = mesh
                .positions
                .iter()
                .filter(|p| p[0] == 0.0 || p[0] == 1.0 || p[1] == 0.0 || p[1] == 1.0)
                .map(|p| p.map(f32::to_bits))
                .collect();
            rim.sort_unstable();
            rim
        };
        assert_eq!(rim(&mesh).len(), 96);
        let after = probe::solid(&h, "Sheet");
        assert!(
            after.hausdorff(&before) < 0.02,
            "{}",
            after.hausdorff(&before)
        );
        let object = author::object_handle(&h.engine, "Sheet").unwrap();
        let slots = h.engine.material_slots(object).unwrap();
        assert_eq!(slots.len(), 2);
        assert!(slots.iter().all(Option::is_some));

        // Without the border constraint the outline may shrink, to the exact count asked for.
        let free = h.ok(
            "mesh.decimate",
            json!({"object": "Sheet", "target_tris": 101, "preserve_boundaries": false,
                "preserve_uv_seams": false, "preserve_sharp": false}),
        );
        assert_eq!(free["triangles"], 101);
        let mesh = author::read_mesh(&h.engine, "Sheet").unwrap();
        check_sheet(&mesh, 0.15);
        assert!(rim(&mesh).len() < 96);
    }

    #[test]
    fn the_object_keeps_its_transform() {
        let mut h = ball();
        author::set_transform(
            &mut h.engine,
            "Ball",
            Some([3.0, -2.0, 0.5]),
            Some([0.3, -0.4, PI / 3.0]),
            Some([2.0, -0.5, 1.5]),
        )
        .unwrap();
        let placed = capture::object(&h.engine, "Ball").unwrap();
        let before = probe::solid(&h, "Ball");
        assert!((before.volume() - 1.5 * 4.0 / 3.0 * PI).abs() < 0.05);
        let result = h.ok("mesh.decimate", json!({"object": "Ball", "ratio": 0.5}));
        assert_eq!(result["triangles"], 1104);
        let after = probe::solid(&h, "Ball");
        // Still wound outwards in the mirrored object, and still where it was.
        assert!(after.closed());
        assert!((after.volume() / before.volume() - 1.0).abs() < 0.02);
        assert!(after.hausdorff(&before) < 0.02);
        let kept = capture::object(&h.engine, "Ball").unwrap();
        assert_eq!(kept.matrix_world, placed.matrix_world);
        assert_eq!(kept.scale, [2.0, -0.5, 1.5]);
        let local = author::read_mesh(&h.engine, "Ball").unwrap();
        let reach = local
            .positions
            .iter()
            .map(|p| p.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt())
            .fold(0.0, f64::max);
        assert!((reach - 1.0).abs() < 0.01, "{reach}");
    }

    #[test]
    fn requests_are_checked() {
        let mut h = ball();
        probe::add(&mut h, "Empty", &author::from_polygons(&[[0.0; 3]], &[]));
        let mesh = author::mesh_handle(&h.engine, "Ball").unwrap();
        h.engine.create_object("Twin", Some(mesh)).unwrap();
        probe::add(&mut h, "Solo", &author::cube(1.0));
        let camera = h.engine.create(Kind::Camera, "Lens").unwrap();
        h.engine.create_object("Lens", Some(camera)).unwrap();
        let bytes = h.engine.exact_save().to_vec();

        for params in [
            json!({"object": "Solo"}),
            json!({"object": "Solo", "ratio": 0.5, "target_tris": 6}),
            json!({"object": "Solo", "ratio": 0.0}),
            json!({"object": "Solo", "ratio": 1.5}),
            json!({"object": "Solo", "ratio": -0.5}),
            json!({"object": "Solo", "target_tris": 0}),
            json!({"object": "Solo", "target_tris": 2.5}),
            json!({"object": "", "ratio": 0.5}),
            json!({"ratio": 0.5}),
            json!({"object": "Solo", "ratio": 0.5, "preserve_sharp": "yes"}),
            json!({"object": "Solo", "ratio": 0.5, "angle": 30}),
        ] {
            let error = h.err("mesh.decimate", params.clone());
            assert_eq!(error.code, ErrorCode::ValidationError, "{params}");
        }
        // Past the schema, the handler refuses the same requests itself.
        for (params, message) in [
            (
                json!({"object": "Solo"}),
                "Provide either ratio or target_tris",
            ),
            (
                json!({"object": "Solo", "ratio": 0.5, "target_tris": 6}),
                "Provide either ratio or target_tris, not both",
            ),
            (
                json!({"object": "Solo", "ratio": 0.0}),
                "'ratio' must be in (0, 1]",
            ),
            (
                json!({"object": "Solo", "ratio": 1.5}),
                "'ratio' must be in (0, 1]",
            ),
            (
                json!({"object": "Solo", "ratio": "half"}),
                "'ratio' must be a finite number",
            ),
            (
                json!({"object": "Solo", "target_tris": 0}),
                "'target_tris' must be at least 1",
            ),
            (
                json!({"object": "Solo", "target_tris": 2.5}),
                "'target_tris' must be a positive integer",
            ),
            (
                json!({"object": "Solo", "target_tris": "6"}),
                "'target_tris' must be a positive integer, got \"6\"",
            ),
            (
                json!({"ratio": 0.5}),
                "'object' is required and must be a non-empty object name",
            ),
            (
                json!({"object": 7, "ratio": 0.5}),
                "'object' must be an object name string, got 7",
            ),
            (
                json!({"object": "Solo", "ratio": 0.5, "preserve_boundaries": 1}),
                "'preserve_boundaries' must be a boolean, got 1",
            ),
            (
                json!({"object": "Empty", "ratio": 0.5}),
                "Object 'Empty' has no faces",
            ),
        ] {
            let error = h
                .reg
                .run(
                    "mesh.decimate",
                    &params,
                    &mut h.engine,
                    &mut h.state,
                    &mut h.config,
                    &h.specs,
                )
                .expect_err("refused");
            assert_eq!(error.code, ErrorCode::ValidationError, "{params}");
            assert_eq!(
                error.message,
                format!("mesh.decimate: {message}"),
                "{params}"
            );
        }

        let error = h.err("mesh.decimate", json!({"object": "Nope", "ratio": 0.5}));
        assert_eq!(error.code, ErrorCode::NotFound);
        assert_eq!(error.message, "Object 'Nope' not found");
        let error = h.err("mesh.decimate", json!({"object": "Lens", "ratio": 0.5}));
        assert_eq!(error.code, ErrorCode::InvalidState);
        assert_eq!(
            error.message,
            "mesh.decimate: Object 'Lens' is a CAMERA object, not a mesh"
        );
        assert_eq!(
            error.details,
            Some(json!({"object": "Lens", "type": "CAMERA"}))
        );
        // Another object uses the ball's mesh.
        for name in ["Ball", "Twin"] {
            let error = h.err("mesh.decimate", json!({"object": name, "ratio": 0.5}));
            assert_eq!(error.code, ErrorCode::InvalidState);
            assert_eq!(
                error.message,
                "mesh.decimate: make the target mesh single-user before replacing geometry"
            );
        }
        assert_eq!(h.engine.exact_save(), bytes.as_slice());
        assert!(!h.state.dirty);
    }

    #[test]
    fn slots_linked_to_the_object_survive() {
        let mut h = ball();
        let mesh = author::mesh_handle(&h.engine, "Ball").unwrap();
        for name in ["Red", "Green"] {
            let material = probe::material(&mut h, name);
            h.engine.append_material(mesh, material).unwrap();
        }
        // The half of the ball with positive x is in the second slot.
        let mut halves = author::read_mesh(&h.engine, "Ball").unwrap();
        halves.material_indices = author::polygons(&halves)
            .iter()
            .map(|face| {
                let x: f32 = face.iter().map(|&v| halves.positions[v as usize][0]).sum();
                i32::from(x > 0.0)
            })
            .collect();
        halves.edges.clear();
        halves.sharp_edge.clear();
        author::replace_mesh(&mut h.engine, "Ball", &halves).unwrap();
        probe::link_slots_to_object(&mut h, "Ball");

        let result = h.ok("mesh.decimate", json!({"object": "Ball", "ratio": 0.5}));
        assert_eq!(result["triangles"], 1104);
        assert_eq!(probe::slot_names(&h, "Ball"), ["Red", "Green"]);
        assert_eq!(probe::object_linked(&h, "Ball"), [true, true]);
        let mesh = author::read_mesh(&h.engine, "Ball").unwrap();
        let mut sides = [0usize; 2];
        for (face, corners) in author::polygons(&mesh).iter().enumerate() {
            let x: f32 = corners.iter().map(|&v| mesh.positions[v as usize][0]).sum();
            if x.abs() > 0.6 {
                assert_eq!(
                    mesh.material_indices[face],
                    i32::from(x > 0.0),
                    "face {face}"
                );
                sides[usize::from(x > 0.0)] += 1;
            }
        }
        assert!(sides[0] > 100 && sides[1] > 100, "{sides:?}");
    }

    #[test]
    fn layers_that_cannot_follow_a_new_topology_are_discarded() {
        let mut h = ball();
        let object = author::object_handle(&h.engine, "Ball").unwrap();
        let mesh = author::mesh_handle(&h.engine, "Ball").unwrap();
        // Sharp edges, a weight group, a UV map and a second one beside it.
        let mut marked = author::read_mesh(&h.engine, "Ball").unwrap();
        marked.sharp_edge = vec![true; marked.edges.len()];
        marked.uvs = vec![[0.25, 0.75]; marked.corner_verts.len()];
        author::replace_mesh(&mut h.engine, "Ball", &marked).unwrap();
        let spare = vec![0.5; 2 * marked.corner_verts.len()];
        h.engine
            .foreach_set_floats(mesh, "uv_layers", "Spare.uv", &spare)
            .unwrap();
        h.engine
            .vertex_group_assign(object, "Grip", &[0, 1, 2], &[1.0, 0.5, 0.25], 0)
            .unwrap();
        h.engine
            .set_json(mesh, "use_fake_user", json!(true))
            .unwrap();
        assert_eq!(probe::uv_maps(&h, "Ball"), ["UVMap", "Spare"]);
        let name = h.engine.get_json(mesh, "name").unwrap();
        let meshes = h.engine.items(Kind::Mesh).len();

        let result = h.ok("mesh.decimate", json!({"object": "Ball", "ratio": 0.5}));
        assert_eq!(result["triangles"], 1104);
        // The active UV map is carried over; what belonged to the old elements is gone.
        assert_eq!(probe::uv_maps(&h, "Ball"), ["UVMap"]);
        let object = author::object_handle(&h.engine, "Ball").unwrap();
        let mesh = author::mesh_handle(&h.engine, "Ball").unwrap();
        let read = h.engine.mesh_read(mesh).unwrap();
        assert!(read.uvs.iter().all(|uv| *uv == [0.25, 0.75]));
        assert!(read.sharp_edge.iter().all(|sharp| !sharp));
        assert!(read.weights.iter().all(Vec::is_empty));
        assert!(h.engine.mesh_vertex_group_names(object).unwrap().is_empty());
        assert_eq!(h.engine.get_json(mesh, "name").unwrap(), name);
        assert_eq!(
            h.engine.get_json(mesh, "use_fake_user").unwrap(),
            json!(true)
        );
        assert_eq!(h.engine.items(Kind::Mesh).len(), meshes);
        assert!(probe::solid(&h, "Ball").closed());

        // Nothing is rewritten when nothing is removed.
        let bytes = h.engine.exact_save().to_vec();
        h.ok("mesh.decimate", json!({"object": "Ball", "ratio": 1.0}));
        assert_eq!(h.engine.exact_save(), bytes.as_slice());
    }

    #[test]
    fn a_budget_may_be_an_integral_float() {
        let mut h = ball();
        let run = |h: &mut Harness, target: Value| {
            let params = json!({"object": "Ball", "target_tris": target});
            h.reg.run(
                "mesh.decimate",
                &params,
                &mut h.engine,
                &mut h.state,
                &mut h.config,
                &h.specs,
            )
        };
        assert_eq!(run(&mut h, json!(500.0)).unwrap()["triangles"], 500);
        for target in [json!(499.5), json!(-2), json!(1e30), json!(u64::MAX)] {
            let error = run(&mut h, target.clone()).unwrap_err();
            assert_eq!(error.code, ErrorCode::ValidationError, "{target}");
            assert_eq!(
                error.message,
                "mesh.decimate: 'target_tris' must be a positive integer"
            );
        }
    }

    #[test]
    fn a_lone_uv_map_keeps_its_name_without_being_the_active_one() {
        let mut h = ball();
        let mesh = author::mesh_handle(&h.engine, "Ball").unwrap();
        let corners = author::read_mesh(&h.engine, "Ball")
            .unwrap()
            .corner_verts
            .len();
        h.engine
            .foreach_set_floats(mesh, "uv_layers", "BakeUV.uv", &vec![0.5; 2 * corners])
            .unwrap();
        probe::forget_active_uv_map(&mut h, "Ball");
        assert_eq!(probe::uv_maps(&h, "Ball"), ["BakeUV"]);

        let result = h.ok("mesh.decimate", json!({"object": "Ball", "ratio": 0.5}));
        assert_eq!(result["triangles"], 1104);
        assert_eq!(probe::uv_maps(&h, "Ball"), ["BakeUV"]);
        let mesh = author::read_mesh(&h.engine, "Ball").unwrap();
        assert_eq!(mesh.uvs.len(), mesh.corner_verts.len());
        assert!(mesh.uvs.iter().all(|uv| *uv == [0.5, 0.5]));
    }
}
