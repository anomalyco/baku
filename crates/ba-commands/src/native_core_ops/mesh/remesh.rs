//! mesh.remesh: voxel remesh of a mesh object into closed manifold triangles.

pub(crate) mod shared;

use crate::native_core_ops::{NativeCommandContext, NativeRegistry};
use ba_protocol::CommandError;
use serde_json::Value;
use shared::{
    commit_result, editable_target, on_gpu, optional_bool, optional_number, params_map,
    positive_mm, read_operand, required_object_name, response_with, scene_mm_per_bu, state_error,
    validate_result, validation, voxel_mm,
};

const CMD: &str = "mesh.remesh";

fn handle_remesh(
    ctx: &mut NativeCommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    let map = params_map(params, CMD)?;
    let name = required_object_name(map, "object", CMD)?;
    let voxel_size = voxel_mm(
        positive_mm(map, "voxel_size_mm", None, CMD)?,
        "voxel_size_mm",
        CMD,
    )?;
    let mode = match map.get("mode") {
        None | Some(Value::Null) => ba_remesh_gpu::Mode::DualContour,
        Some(Value::String(mode)) => match mode.as_str() {
            "dual_contour" => ba_remesh_gpu::Mode::DualContour,
            "surface_nets" => ba_remesh_gpu::Mode::SurfaceNets,
            other => {
                return Err(validation(CMD, format!("unknown mode '{other}'"))
                    .with_hint("Use dual_contour or surface_nets."));
            }
        },
        Some(other) => {
            return Err(validation(
                CMD,
                format!("'mode' must be a string, got {other}"),
            ));
        }
    };
    let adaptivity = optional_number(map, "adaptivity", Some(0.0), CMD)?.unwrap_or(0.0);
    if !(0.0..1.0).contains(&adaptivity) {
        return Err(validation(CMD, "'adaptivity' must be in [0, 1)"));
    }
    let preserve_sharp = optional_bool(map, "preserve_sharp", true, CMD)?;
    let transfer_attributes = optional_bool(map, "transfer_attributes", true, CMD)?;

    let mm_per_bu = scene_mm_per_bu(ctx.engine, CMD)?;
    let (object, mesh) = editable_target(ctx.engine, &name, CMD)?;
    let input = read_operand(ctx.engine, object, mesh, &name, mm_per_bu, false, CMD)?;
    input.mesh.validate().map_err(|error| {
        validation(
            CMD,
            format!("input mesh '{name}' failed validation: {error}"),
        )
    })?;

    let settings = ba_remesh_gpu::Settings {
        voxel_size,
        mode,
        smooth_radius: 0.0,
        transfer_attributes,
        ..Default::default()
    };
    // The surface is sampled on the compute device; there is no host fallback.
    let (result, slot) = on_gpu(ctx.config, CMD, "remesh", |device| {
        ba_remesh_gpu::remesh_adaptive(
            &device.device,
            &device.queue,
            &input.mesh,
            settings,
            adaptivity,
            preserve_sharp,
        )
        .map_err(|error| state_error(CMD, format!("GPU remesh failed: {error}")))
    })?;

    if result.triangles.is_empty() {
        return Err(state_error(
            CMD,
            format!("GPU remesh produced an empty mesh for '{name}'"),
        ));
    }
    validate_result(&result, input.slots.len(), CMD)?;
    let uv_name = input.uv_name.as_deref().unwrap_or("UVMap");
    let (vertices, triangles) =
        commit_result(ctx.engine, &name, &input, &result, &[], uv_name, CMD)?;
    Ok(response_with(&name, vertices, triangles, slot))
}

pub fn register(reg: &mut NativeRegistry) {
    reg.register(CMD, handle_remesh);
}

#[cfg(test)]
mod tests {
    use super::shared::probe::{self, Solid};
    use crate::native_core_ops::geom::{author, capture};
    use crate::native_core_ops::testkit::Harness;
    use ba_core::dom::Kind;
    use ba_protocol::ErrorCode;
    use serde_json::{Value, json};
    use std::f64::consts::PI;

    /// A cube with half-size 1 or a unit sphere: two metres across at the default unit scale.
    fn scene(shape: &str) -> Harness {
        let mut h = Harness::empty();
        let geometry = match shape {
            "Box" => author::cube(1.0),
            _ => author::uv_sphere(1.0, 32, 16),
        };
        probe::add(&mut h, shape, &geometry);
        h
    }

    /// Remeshes, or checks the refusal where there is no compute device to sample the
    /// surface on: the scene must then be left as it was.
    fn remesh(h: &mut Harness, params: Value) -> Option<Value> {
        probe::own_slots(h);
        if probe::has_gpu() {
            return Some(h.ok("mesh.remesh", params));
        }
        let bytes = h.engine.exact_save().to_vec();
        let dirty = h.state.dirty;
        let error = h.err("mesh.remesh", params);
        assert_eq!(error.code, ErrorCode::InvalidState);
        assert!(
            error
                .message
                .starts_with("mesh.remesh: GPU remesh unavailable: "),
            "{}",
            error.message
        );
        assert_eq!(
            error.fix_hint.as_deref(),
            Some("Ensure a wgpu adapter is available (Metal/Vulkan/DX12).")
        );
        assert_eq!(h.engine.exact_save(), bytes.as_slice());
        assert_eq!(h.state.dirty, dirty);
        None
    }

    /// The object's mesh must be the triangles the result counts, closed and wound outwards.
    fn remeshed(h: &Harness, result: &Value, name: &str) -> Solid {
        let mesh = author::read_mesh(&h.engine, name).unwrap();
        assert_eq!(result["object"], name);
        assert_eq!(result["vertices"], mesh.positions.len());
        assert_eq!(result["triangles"], author::polygons(&mesh).len());
        assert!(author::polygons(&mesh).iter().all(|face| face.len() == 3));
        assert!(mesh.sharp_face.iter().all(|sharp| !sharp));
        let solid = probe::solid(h, name);
        assert!(solid.closed(), "{name} is not closed");
        assert!(solid.volume() > 0.0);
        solid
    }

    #[test]
    fn the_new_surface_follows_the_old_one() {
        for shape in ["Box", "Ball"] {
            let mut counts = Vec::new();
            for voxel_mm in [200.0, 100.0] {
                let mut h = scene(shape);
                let before = probe::solid(&h, shape);
                let params = json!({"object": shape, "voxel_size_mm": voxel_mm});
                let Some(result) = remesh(&mut h, params.clone()) else {
                    return;
                };
                let after = remeshed(&h, &result, shape);
                let voxel = voxel_mm / 1000.0;
                let distance = after.hausdorff(&before);
                assert!(distance < voxel, "{shape} at {voxel_mm} mm: {distance}");
                let volume = after.volume() / before.volume();
                assert!(
                    (volume - 1.0).abs() < 0.05,
                    "{shape} at {voxel_mm} mm: {volume}"
                );
                assert!(probe::longest_edge(&after) < 3.0 * voxel);
                counts.push(after.triangles.len());

                // The same request gives the same mesh.
                let mut again = scene(shape);
                remesh(&mut again, params).unwrap();
                assert_eq!(
                    author::read_mesh(&again.engine, shape).unwrap(),
                    author::read_mesh(&h.engine, shape).unwrap()
                );
            }
            assert!(counts[1] > 3 * counts[0], "{shape}: {counts:?}");
        }
    }

    #[test]
    fn modes_and_adaptivity_change_the_triangulation() {
        let mut uniform = scene("Box");
        let params = json!({"object": "Box", "voxel_size_mm": 100.0});
        let Some(result) = remesh(&mut uniform, params) else {
            return;
        };
        let before = probe::solid(&scene("Box"), "Box");
        let sharp = remeshed(&uniform, &result, "Box");
        // Dual contouring puts vertices on the cube's corners.
        let (reach, _) = sharp.radii([0.0; 3]);
        assert!((reach - 3f64.sqrt()).abs() < 0.02, "{reach}");

        let mut adaptive = scene("Box");
        let result = remesh(
            &mut adaptive,
            json!({"object": "Box", "voxel_size_mm": 100.0, "adaptivity": 0.6}),
        )
        .unwrap();
        let fewer = remeshed(&adaptive, &result, "Box");
        assert!(
            2 * fewer.triangles.len() < sharp.triangles.len(),
            "{} of {}",
            fewer.triangles.len(),
            sharp.triangles.len()
        );
        assert!(fewer.hausdorff(&before) < 0.1);
        assert!((fewer.volume() / 8.0 - 1.0).abs() < 0.05);

        for params in [
            json!({"object": "Box", "voxel_size_mm": 100.0, "mode": "surface_nets"}),
            json!({"object": "Box", "voxel_size_mm": 100.0, "preserve_sharp": false}),
        ] {
            let mut h = scene("Box");
            let result = remesh(&mut h, params.clone()).unwrap();
            let round = remeshed(&h, &result, "Box");
            // Surface nets round the corners off.
            let (reach, _) = round.radii([0.0; 3]);
            assert!(reach < 3f64.sqrt() - 0.02, "{params}: {reach}");
            assert!(round.hausdorff(&before) < 0.1, "{params}");
            assert!((round.volume() / 8.0 - 1.0).abs() < 0.05, "{params}");
        }
    }

    /// A cube whose top and bottom halves use two material slots, with a UV map.
    fn painted() -> Harness {
        let mut h = scene("Box");
        let mesh = author::mesh_handle(&h.engine, "Box").unwrap();
        for name in ["Red", "Blue"] {
            let material = h.engine.create(Kind::Material, name).unwrap();
            h.engine.append_material(mesh, material).unwrap();
        }
        let mut geometry = author::cube(1.0);
        geometry.material_indices = vec![0, 1, 0, 1, 0, 1];
        geometry.uvs = (0..24)
            .map(|corner| [(corner % 4) as f32 / 4.0, (corner / 4) as f32 / 6.0])
            .collect();
        author::replace_mesh(&mut h.engine, "Box", &geometry).unwrap();
        h
    }

    #[test]
    fn materials_and_the_uv_map_are_reprojected() {
        let mut h = painted();
        let Some(result) = remesh(&mut h, json!({"object": "Box", "voxel_size_mm": 100.0})) else {
            return;
        };
        remeshed(&h, &result, "Box");
        let mesh = author::read_mesh(&h.engine, "Box").unwrap();
        assert_eq!(mesh.uvs.len(), mesh.corner_verts.len());
        // Reprojection may step a hair past the mapped range at a seam.
        assert!(
            mesh.uvs
                .iter()
                .flatten()
                .all(|x| (-0.05..=1.05).contains(x))
        );
        let used = |slot: i32| mesh.material_indices.iter().filter(|&&m| m == slot).count();
        assert!(used(0) > 100 && used(1) > 100, "{} {}", used(0), used(1));
        assert_eq!(used(0) + used(1), mesh.material_indices.len());
        let object = author::object_handle(&h.engine, "Box").unwrap();
        let slots = h.engine.material_slots(object).unwrap();
        let names: Vec<Value> = slots
            .iter()
            .map(|slot| h.engine.get_json(slot.unwrap(), "name").unwrap())
            .collect();
        assert_eq!(names, ["Red", "Blue"]);

        let mut h = painted();
        let result = remesh(
            &mut h,
            json!({"object": "Box", "voxel_size_mm": 100.0, "transfer_attributes": false}),
        )
        .unwrap();
        remeshed(&h, &result, "Box");
        let mesh = author::read_mesh(&h.engine, "Box").unwrap();
        assert!(mesh.uvs.is_empty());
        assert!(mesh.material_indices.iter().all(|&m| m == 0));
        let object = author::object_handle(&h.engine, "Box").unwrap();
        assert_eq!(h.engine.material_slots(object).unwrap().len(), 2);
    }

    #[test]
    fn the_object_keeps_its_transform() {
        let mut h = scene("Ball");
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
        let Some(result) = remesh(&mut h, json!({"object": "Ball", "voxel_size_mm": 100.0})) else {
            return;
        };
        // Voxels are world-space cubes, whatever the object's scale.
        let after = remeshed(&h, &result, "Ball");
        assert!(after.hausdorff(&before) < 0.1);
        assert!((after.volume() / before.volume() - 1.0).abs() < 0.05);
        assert!(probe::longest_edge(&after) < 0.3);
        assert_eq!(
            capture::object(&h.engine, "Ball").unwrap().matrix_world,
            placed.matrix_world
        );
    }

    #[test]
    fn requests_are_checked() {
        let mut h = scene("Box");
        probe::add(&mut h, "Empty", &author::from_polygons(&[[0.0; 3]], &[]));
        probe::add(&mut h, "Shared", &author::cube(1.0));
        let mesh = author::mesh_handle(&h.engine, "Shared").unwrap();
        h.engine.create_object("Twin", Some(mesh)).unwrap();
        let camera = h.engine.create(Kind::Camera, "Lens").unwrap();
        h.engine.create_object("Lens", Some(camera)).unwrap();
        let bytes = h.engine.exact_save().to_vec();

        for params in [
            json!({"object": "Box"}),
            json!({"voxel_size_mm": 100.0}),
            json!({"object": "Box", "voxel_size_mm": 0.0}),
            json!({"object": "Box", "voxel_size_mm": -5.0}),
            json!({"object": "Box", "voxel_size_mm": 100.0, "mode": "marching_cubes"}),
            json!({"object": "Box", "voxel_size_mm": 100.0, "adaptivity": 1.0}),
            json!({"object": "Box", "voxel_size_mm": 100.0, "adaptivity": -0.1}),
            json!({"object": "Box", "voxel_size_mm": 100.0, "preserve_sharp": 1}),
            json!({"object": "Box", "voxel_size_mm": 100.0, "smooth": 2}),
        ] {
            let error = h.err("mesh.remesh", params.clone());
            assert_eq!(error.code, ErrorCode::ValidationError, "{params}");
        }
        // Past the schema, the handler refuses the same requests itself.
        for (params, message) in [
            (json!({"object": "Box"}), "'voxel_size_mm' is required"),
            (
                json!({"voxel_size_mm": 100.0}),
                "'object' is required and must be a non-empty object name",
            ),
            (
                json!({"object": "Box", "voxel_size_mm": 0.0}),
                "'voxel_size_mm' must be greater than 0 mm",
            ),
            (
                json!({"object": "Box", "voxel_size_mm": "1"}),
                "'voxel_size_mm' must be a finite number",
            ),
            (
                json!({"object": "Box", "voxel_size_mm": 100.0, "mode": "marching_cubes"}),
                "unknown mode 'marching_cubes'",
            ),
            (
                json!({"object": "Box", "voxel_size_mm": 100.0, "mode": 3}),
                "'mode' must be a string, got 3",
            ),
            (
                json!({"object": "Box", "voxel_size_mm": 100.0, "adaptivity": 1.0}),
                "'adaptivity' must be in [0, 1)",
            ),
            (
                json!({"object": "Box", "voxel_size_mm": 100.0, "transfer_attributes": "no"}),
                "'transfer_attributes' must be a boolean, got \"no\"",
            ),
            (
                json!({"object": "Empty", "voxel_size_mm": 100.0}),
                "Object 'Empty' has no faces",
            ),
        ] {
            let error = h
                .reg
                .run(
                    "mesh.remesh",
                    &params,
                    &mut h.engine,
                    &mut h.state,
                    &mut h.config,
                    &h.specs,
                )
                .expect_err("refused");
            assert_eq!(error.code, ErrorCode::ValidationError, "{params}");
            assert_eq!(error.message, format!("mesh.remesh: {message}"), "{params}");
        }

        let error = h.err(
            "mesh.remesh",
            json!({"object": "Nope", "voxel_size_mm": 100.0}),
        );
        assert_eq!(error.code, ErrorCode::NotFound);
        assert_eq!(error.message, "Object 'Nope' not found");
        let error = h.err(
            "mesh.remesh",
            json!({"object": "Lens", "voxel_size_mm": 100.0}),
        );
        assert_eq!(error.code, ErrorCode::InvalidState);
        assert_eq!(
            error.message,
            "mesh.remesh: Object 'Lens' is a CAMERA object, not a mesh"
        );
        let error = h.err(
            "mesh.remesh",
            json!({"object": "Twin", "voxel_size_mm": 100.0}),
        );
        assert_eq!(error.code, ErrorCode::InvalidState);
        assert_eq!(
            error.message,
            "mesh.remesh: make the target mesh single-user before replacing geometry"
        );
        assert_eq!(h.engine.exact_save(), bytes.as_slice());
        assert!(!h.state.dirty);

        // A size the grid cannot hold is refused before the mesh is read.
        for size in [1e-60, 1e300] {
            let error = h.err(
                "mesh.remesh",
                json!({"object": "Nope", "voxel_size_mm": size}),
            );
            assert_eq!(error.code, ErrorCode::ValidationError, "{size}");
            assert_eq!(
                error.message,
                "mesh.remesh: 'voxel_size_mm' is outside the range of sizes in millimetres"
            );
        }

        // A voxel far larger than the object resolves no surface.
        probe::own_slots(&mut h);
        if probe::has_gpu() {
            let error = h.err(
                "mesh.remesh",
                json!({"object": "Box", "voxel_size_mm": 50000.0}),
            );
            assert_eq!(error.code, ErrorCode::InvalidState, "{}", error.message);
            assert!(
                error.message.starts_with("mesh.remesh: GPU remesh "),
                "{}",
                error.message
            );
            assert_eq!(h.engine.exact_save(), bytes.as_slice());
        }
    }

    #[test]
    fn sampling_takes_one_of_the_gpu_slots() {
        use crate::handlers::jobs::with_request_cancel;
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;

        let params = json!({"object": "Box", "voxel_size_mm": 200.0});
        let mut h = scene("Box");
        h.config.gpu_slots = 1;
        if let Some(result) = remesh(&mut h, params.clone()) {
            assert_eq!(result["gpu_slot"]["slot"], 1);
            assert_eq!(result["gpu_slot"]["slots"], 1);
            assert!(result["gpu_wait_ms"].as_f64().unwrap() >= 0.0);
            // Without slots there is no admission to report.
            h.config.gpu_slots = 0;
            let result = remesh(&mut h, params.clone()).unwrap();
            assert!(result.get("gpu_slot").is_none() && result.get("gpu_wait_ms").is_none());
            h.config.gpu_slots = 1;
        }

        // While something else holds the only slot, a request that is cancelled gives up
        // waiting and leaves the mesh alone, with or without a device.
        let prefix = ba_supervisor::gpu_slot_prefix(&h.config);
        let held = ba_supervisor::gpu_slot::try_acquire(&prefix, 1).unwrap();
        assert!(held.is_some());
        let bytes = h.engine.exact_save().to_vec();
        h.state.dirty = false;
        let gone = Arc::new(AtomicBool::new(true));
        let error = with_request_cancel(gone, || h.err("mesh.remesh", params));
        assert_eq!(error.code, ErrorCode::JobCancelled, "{}", error.message);
        assert_eq!(error.details.unwrap()["waiting_for"], "slot");
        assert_eq!(h.engine.exact_save(), bytes.as_slice());
        assert!(!h.state.dirty);
    }

    #[test]
    fn the_mesh_keeps_its_name_and_its_uv_maps_name() {
        let mut h = scene("Box");
        let object = author::object_handle(&h.engine, "Box").unwrap();
        let mesh = author::mesh_handle(&h.engine, "Box").unwrap();
        let uvs: Vec<f32> = (0..48).map(|i| i as f32 / 48.0).collect();
        h.engine
            .foreach_set_floats(mesh, "uv_layers", "BakeUV.uv", &uvs)
            .unwrap();
        h.engine
            .foreach_set_floats(mesh, "uv_layers", "Spare.uv", &uvs)
            .unwrap();
        h.engine
            .vertex_group_assign(object, "Grip", &[], &[1.0; 8], 0)
            .unwrap();
        let name = h.engine.get_json(mesh, "name").unwrap();
        let meshes = h.engine.items(Kind::Mesh).len();
        let params = json!({"object": "Box", "voxel_size_mm": 100.0});
        let Some(result) = remesh(&mut h, params) else {
            return;
        };
        remeshed(&h, &result, "Box");
        // The active map is reprojected under its name; the rest described vertices and
        // corners that are gone.
        assert_eq!(probe::uv_maps(&h, "Box"), ["BakeUV"]);
        let object = author::object_handle(&h.engine, "Box").unwrap();
        let mesh = author::mesh_handle(&h.engine, "Box").unwrap();
        assert!(h.engine.mesh_vertex_group_names(object).unwrap().is_empty());
        assert_eq!(h.engine.get_json(mesh, "name").unwrap(), name);
        assert_eq!(h.engine.items(Kind::Mesh).len(), meshes);
    }
}
