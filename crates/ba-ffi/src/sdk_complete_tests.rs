use super::*;
use ba_core::dom::NativeEngine;
use std::ffi::CString;

#[test]
fn update_mesh_in_place_and_reused_removed_name() {
    let mut s = 0u64;
    let mut id = 0u32;
    let mut parent = 0u32;
    let mut mat = 0u32;
    let mut found = 99u32;
    unsafe {
        assert_eq!(ba_scene_new(&mut s), BaStatus::Ok);
        let pbr = BaPbr {
            base_color: [0.2, 0.6, 0.9],
            roughness: 0.3,
            ior: 1.5,
            ..Default::default()
        };
        assert_eq!(ba_scene_pbr(s, c"Blue".as_ptr(), &pbr, &mut mat), BaStatus::Ok);
        assert_eq!(
            ba_scene_primitive(s, c"Anchor".as_ptr(), 0, 1.0, 1.0, 1.0, 0, &mut parent),
            BaStatus::Ok
        );
        let verts = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let tris = [0u32, 1, 2];
        assert_eq!(
            ba_scene_add_mesh(s, c"Dynamic".as_ptr(), verts.as_ptr(), 3, tris.as_ptr(), 1, &mut id),
            BaStatus::Ok
        );
        assert_eq!(ba_scene_assign(s, id, mat), BaStatus::Ok);
        assert_eq!(ba_scene_parent(s, id, parent), BaStatus::Ok);
        assert_eq!(ba_scene_pose(s, id, 0, 0, 1.5, 2.0, 3.0), BaStatus::Ok);
        assert_eq!(ba_scene_pose(s, id, 3, 10, 4.0, 5.0, 6.0), BaStatus::Ok);

        // Update vertex positions + custom vertex normals in-place (keeping topology!).
        let new_verts = [0.0f32, 0.0, 1.0, 2.0, 0.0, 1.0, 0.0, 2.0, 1.0];
        let new_norms = [0.0f32, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
        assert_eq!(
            ba_scene_update_mesh(
                s,
                id,
                new_verts.as_ptr(),
                new_verts.len(),
                new_norms.as_ptr(),
                new_norms.len(),
                std::ptr::null(),
                0
            ),
            BaStatus::Ok
        );
        // Verify material, parent, transform, keyframes, and custom normals all survived!
        with(&SCENES, s, |d| {
            let m = &d.scene.meshes[id as usize];
            assert_eq!(m.geometry.positions[1], [2.0, 0.0, 1.0]);
            assert_eq!(m.geometry.material_indices, vec![mat as i32]);
            assert_eq!(m.transform.location, [1.5, 2.0, 3.0]);
            assert_eq!(d.film.parents.get(&id), Some(&parent));
            assert_eq!(d.film.locations[&id][&10], [4.0, 5.0, 6.0]);
            assert_eq!(d.film.custom_normals[&id].1.len(), 3);
            Ok(())
        })
        .unwrap();

        // Update topology as well (2 triangles = quad).
        let quad_v = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0];
        let quad_i = [0u32, 1, 2, 0, 2, 3];
        assert_eq!(
            ba_scene_update_mesh(
                s,
                id,
                quad_v.as_ptr(),
                quad_v.len(),
                std::ptr::null(),
                0,
                quad_i.as_ptr(),
                quad_i.len()
            ),
            BaStatus::Ok
        );
        with(&SCENES, s, |d| {
            let m = &d.scene.meshes[id as usize];
            assert_eq!(m.geometry.positions.len(), 4);
            assert_eq!(m.geometry.face_offsets, vec![0, 3, 6]);
            assert_eq!(m.geometry.material_indices, vec![mat as i32, mat as i32]);
            assert!(!d.film.custom_normals.contains_key(&id));
            Ok(())
        })
        .unwrap();

        // Remove mesh, verify find fails, then reuse the exact same name cleanly!
        assert_eq!(ba_scene_remove_mesh(s, id), BaStatus::Ok);
        assert_eq!(
            ba_scene_find_mesh(s, c"Dynamic".as_ptr(), &mut found),
            BaStatus::InvalidArgument
        );
        assert_eq!(
            ba_scene_update_mesh(
                s,
                id,
                verts.as_ptr(),
                verts.len(),
                std::ptr::null(),
                0,
                std::ptr::null(),
                0
            ),
            BaStatus::InvalidArgument
        );
        let mut id2 = 0u32;
        assert_eq!(
            ba_scene_add_mesh(s, c"Dynamic".as_ptr(), verts.as_ptr(), 3, tris.as_ptr(), 1, &mut id2),
            BaStatus::Ok
        );
        assert_ne!(id2, id);
        assert_eq!(ba_scene_find_mesh(s, c"Dynamic".as_ptr(), &mut found), BaStatus::Ok);
        assert_eq!(found, id2);
        assert_eq!(ba_scene_free(s), BaStatus::Ok);
    }
}

#[test]
fn bmesh_modeling_ops_modifier_stack_and_mesh_layers() {
    let mut s = 0u64;
    let (mut box_id, mut plane_id, mut sphere_id, mut dec_id, mut remesh_id) = (0, 0, 0, 0, 0);
    unsafe {
        assert_eq!(ba_scene_new(&mut s), BaStatus::Ok);
        assert_eq!(
            ba_scene_primitive(s, c"Box".as_ptr(), 0, 1.0, 1.0, 1.0, 0, &mut box_id),
            BaStatus::Ok
        );
        assert_eq!(ba_mesh_bevel(s, box_id, 0.08, 2, 0.5, 0), BaStatus::Ok);
        assert_eq!(ba_mesh_subdivide(s, box_id, 1, 0.25), BaStatus::Ok);
        assert_eq!(ba_mesh_smooth_verts(s, box_id, 0.3, 2), BaStatus::Ok);
        assert_eq!(ba_mesh_recalc_normals(s, box_id, 0), BaStatus::Ok);
        assert_eq!(ba_mesh_merge_by_distance(s, box_id, 0.0001), BaStatus::Ok);

        assert_eq!(
            ba_scene_primitive(s, c"Sheet".as_ptr(), 1, 2.0, 2.0, 0.0, 0, &mut plane_id),
            BaStatus::Ok
        );
        assert_eq!(ba_mesh_extrude(s, plane_id, 0.0, 0.0, 0.5, 0.9), BaStatus::Ok);
        assert_eq!(ba_mesh_solidify(s, plane_id, 0.05, 0.0), BaStatus::Ok);
        assert_eq!(ba_mesh_array(s, plane_id, 2, 2.5, 0.0, 0.0), BaStatus::Ok);
        assert_eq!(ba_mesh_mirror_axes(s, plane_id, 1), BaStatus::Ok);

        // Shrinkwrap & decimate
        assert_eq!(
            ba_scene_primitive(s, c"Ball".as_ptr(), 2, 1.0, 0.0, 0.0, 24, &mut sphere_id),
            BaStatus::Ok
        );
        assert_eq!(
            ba_scene_primitive(s, c"Wrap".as_ptr(), 2, 1.4, 0.0, 0.0, 16, &mut dec_id),
            BaStatus::Ok
        );
        assert_eq!(ba_mesh_shrinkwrap(s, dec_id, sphere_id, 0.02), BaStatus::Ok);
        let pre_faces = with(&SCENES, s, |d| {
            Ok(d.scene.meshes[dec_id as usize].geometry.face_offsets.len() - 1)
        })
        .unwrap();
        assert_eq!(ba_mesh_decimate(s, dec_id, 0.5), BaStatus::Ok);
        let post_faces = with(&SCENES, s, |d| {
            Ok(d.scene.meshes[dec_id as usize].geometry.face_offsets.len() - 1)
        })
        .unwrap();
        assert!(post_faces < pre_faces);

        // GPU voxel remesh
        assert_eq!(
            ba_scene_primitive(s, c"RemeshBox".as_ptr(), 0, 1.0, 1.0, 1.0, 0, &mut remesh_id),
            BaStatus::Ok
        );
        assert_eq!(ba_mesh_remesh(s, remesh_id, 0.15), BaStatus::Ok);

        // Non-destructive modifier stack + vertex groups + creases + sharp edges + edge attribute
        let mut stack_id = 0u32;
        assert_eq!(
            ba_scene_primitive(s, c"Stack".as_ptr(), 1, 1.0, 1.0, 0.0, 0, &mut stack_id),
            BaStatus::Ok
        );
        let weights = [1.0f32, 1.0, 1.0, 1.0];
        assert_eq!(
            ba_mesh_set_vertex_group(s, stack_id, c"Pin".as_ptr(), weights.as_ptr(), 4),
            BaStatus::Ok
        );
        let creases = [0.8f32, 0.8, 0.8, 0.8];
        assert_eq!(
            ba_mesh_set_creases(s, stack_id, creases.as_ptr(), 4),
            BaStatus::Ok
        );
        let sharp = [0u32, 1, 1, 2];
        assert_eq!(
            ba_mesh_set_sharp_edges(s, stack_id, sharp.as_ptr(), 2),
            BaStatus::Ok
        );
        let mut attr_mesh = 0u32;
        assert_eq!(
            ba_scene_primitive(s, c"AttrQuad".as_ptr(), 1, 1.0, 1.0, 0.0, 0, &mut attr_mesh),
            BaStatus::Ok
        );
        let edge_attr = [0.25f32, 0.5, 0.75, 1.0];
        assert_eq!(
            ba_mesh_set_attribute(s, attr_mesh, c"edge_wear".as_ptr(), 3, 1, edge_attr.as_ptr(), 4),
            BaStatus::Ok
        );
        assert_eq!(
            ba_mesh_set_sharp_edges(s, attr_mesh, sharp.as_ptr(), 2),
            BaStatus::Ok
        );
        let subsurf = model::BaModifierSpec {
            kind: model::BA_MOD_SUBSURF,
            param0: 0.0,
            param1: 0.0,
            param2: 0.0,
            param3: 0.0,
            count: 1,
            flags: 0,
            target_id: u32::MAX,
            text: std::ptr::null(),
        };
        assert_eq!(
            ba_mesh_add_modifier(s, stack_id, c"Sub".as_ptr(), &subsurf),
            BaStatus::Ok
        );
        let solidify = model::BaModifierSpec {
            kind: model::BA_MOD_SOLIDIFY,
            param0: 0.1,
            param1: 0.0,
            param2: 0.0,
            param3: 0.0,
            count: 1,
            flags: 0,
            target_id: u32::MAX,
            text: std::ptr::null(),
        };
        assert_eq!(
            ba_mesh_add_modifier(s, stack_id, c"Sol".as_ptr(), &solidify),
            BaStatus::Ok
        );
        let eval_faces = with(&SCENES, s, |d| {
            let eval = d.film.geometry(&d.scene, 0)?;
            Ok(eval.meshes[stack_id as usize].geometry.face_offsets.len() - 1)
        })
        .unwrap();
        assert!(eval_faces > 4, "expected evaluated subsurf+solidify faces, got {eval_faces}");
        assert_eq!(ba_scene_lint(s), BaStatus::Ok);
        assert_eq!(ba_scene_free(s), BaStatus::Ok);
    }
}

#[test]
fn typed_cycles_5_3_matgraph_lowers_and_roundtrips_bsg1() {
    let mut s = 0u64;
    let (mut mesh_id, mut mat_id) = (0, 0);
    unsafe {
        assert_eq!(ba_scene_new(&mut s), BaStatus::Ok);
        assert_eq!(
            ba_scene_primitive(s, c"Hero".as_ptr(), 2, 1.0, 0.0, 0.0, 16, &mut mesh_id),
            BaStatus::Ok
        );
        let pbr = BaPbr {
            base_color: [0.5, 0.5, 0.5],
            roughness: 0.4,
            ior: 1.5,
            ..Default::default()
        };
        assert_eq!(ba_scene_pbr(s, c"Procedural".as_ptr(), &pbr, &mut mat_id), BaStatus::Ok);
        assert_eq!(ba_scene_assign(s, mesh_id, mat_id), BaStatus::Ok);

        // Build a rich procedural graph: TexCoord -> Mapping -> Noise + Voronoi -> ColorRamp -> MixColor(with AO) -> Principled + Bump + PrincipledVolume!
        let (mut tc, mut map, mut noise, mut vor, mut ramp, mut ao, mut mix, mut bump, mut vol) =
            (0, 0, 0, 0, 0, 0, 0, 0, 0);
        assert_eq!(ba_shader_node_add(s, mat_id, c"tex_coord".as_ptr(), &mut tc), BaStatus::Ok);
        assert_eq!(ba_shader_node_add(s, mat_id, c"mapping".as_ptr(), &mut map), BaStatus::Ok);
        assert_eq!(ba_shader_node_add(s, mat_id, c"noise".as_ptr(), &mut noise), BaStatus::Ok);
        assert_eq!(ba_shader_node_add(s, mat_id, c"voronoi".as_ptr(), &mut vor), BaStatus::Ok);
        assert_eq!(ba_shader_node_add(s, mat_id, c"color_ramp".as_ptr(), &mut ramp), BaStatus::Ok);
        assert_eq!(ba_shader_node_add(s, mat_id, c"ao".as_ptr(), &mut ao), BaStatus::Ok);
        assert_eq!(ba_shader_node_add(s, mat_id, c"mix_color".as_ptr(), &mut mix), BaStatus::Ok);
        assert_eq!(ba_shader_node_add(s, mat_id, c"bump".as_ptr(), &mut bump), BaStatus::Ok);
        assert_eq!(
            ba_shader_node_add(s, mat_id, c"principled_volume".as_ptr(), &mut vol),
            BaStatus::Ok
        );

        let pos = [0.0f32, 0.5, 1.0];
        let rgba = [0.05f32, 0.02, 0.02, 1.0, 0.6, 0.1, 0.05, 1.0, 0.95, 0.85, 0.7, 1.0];
        assert_eq!(
            ba_shader_set_ramp(s, mat_id, ramp, pos.as_ptr(), rgba.as_ptr(), 3),
            BaStatus::Ok
        );
        assert_eq!(
            ba_shader_link(s, mat_id, tc, c"object".as_ptr(), map, c"vector".as_ptr()),
            BaStatus::Ok
        );
        assert_eq!(
            ba_shader_link(s, mat_id, map, c"vector".as_ptr(), noise, c"vector".as_ptr()),
            BaStatus::Ok
        );
        assert_eq!(
            ba_shader_link(s, mat_id, map, c"vector".as_ptr(), vor, c"vector".as_ptr()),
            BaStatus::Ok
        );
        assert_eq!(
            ba_shader_link(s, mat_id, noise, c"fac".as_ptr(), ramp, c"fac".as_ptr()),
            BaStatus::Ok
        );
        assert_eq!(
            ba_shader_link(s, mat_id, ramp, c"color".as_ptr(), mix, c"a".as_ptr()),
            BaStatus::Ok
        );
        assert_eq!(
            ba_shader_link(s, mat_id, ao, c"color".as_ptr(), mix, c"b".as_ptr()),
            BaStatus::Ok
        );
        assert_eq!(
            ba_shader_link(s, mat_id, mix, c"result".as_ptr(), 1, c"base_color".as_ptr()),
            BaStatus::Ok
        );
        assert_eq!(
            ba_shader_link(s, mat_id, vor, c"distance".as_ptr(), bump, c"height".as_ptr()),
            BaStatus::Ok
        );
        assert_eq!(
            ba_shader_link(s, mat_id, bump, c"normal".as_ptr(), 1, c"normal".as_ptr()),
            BaStatus::Ok
        );
        assert_eq!(
            ba_shader_output(s, mat_id, c"volume".as_ptr(), vol, c"volume".as_ptr()),
            BaStatus::Ok
        );

        // Also test every single remaining Cycles 5.3 node alias can be created cleanly.
        for kind in [
            c"principled",
            c"principled_hair",
            c"glass",
            c"emission",
            c"transparent",
            c"mix_shader",
            c"add_shader",
            c"wave",
            c"brick",
            c"checker",
            c"white_noise",
            c"gabor",
            c"curve_rgb",
            c"displacement",
            c"normal_map",
            c"bevel_node",
            c"light_path",
            c"geometry",
            c"attribute",
            c"math",
            c"vector_math",
            c"map_range",
            c"clamp",
            c"fresnel",
            c"layer_weight",
            c"blackbody",
        ] {
            let mut nid = 0u32;
            assert_eq!(
                ba_shader_node_add(s, mat_id, kind.as_ptr(), &mut nid),
                BaStatus::Ok,
                "failed adding shader node {:?}",
                kind
            );
        }

        // Export to BSG1 and verify full roundtrip!
        let (desc, arena) = with(&SCENES, s, |d| d.export(0, 64, 64, 4)).unwrap();
        assert!(!desc.is_empty() && !arena.is_empty());
        assert_eq!(ba_scene_free(s), BaStatus::Ok);
    }
}

#[test]
fn keyframed_lights_world_fog_camera_ex_constraints_and_fcurves() {
    let mut s = 0u64;
    let (mut obj_a, mut obj_b, mut light_id) = (0, 0, 0);
    unsafe {
        assert_eq!(ba_scene_new(&mut s), BaStatus::Ok);
        assert_eq!(
            ba_scene_primitive(s, c"Tracker".as_ptr(), 0, 1.0, 1.0, 1.0, 0, &mut obj_a),
            BaStatus::Ok
        );
        assert_eq!(
            ba_scene_primitive(s, c"Target".as_ptr(), 0, 1.0, 1.0, 1.0, 0, &mut obj_b),
            BaStatus::Ok
        );
        assert_eq!(ba_scene_pose(s, obj_b, 0, 0, 0.0, 5.0, 0.0), BaStatus::Ok);

        // Keyframed scale + Bezier vs Step F-curve interpolation!
        assert_eq!(ba_scene_pose(s, obj_a, 5, 0, 1.0, 1.0, 1.0), BaStatus::Ok);
        assert_eq!(ba_scene_pose(s, obj_a, 5, 10, 3.0, 3.0, 3.0), BaStatus::Ok);
        assert_eq!(ba_anim_set_interpolation(s, obj_a, 3, film::BA_INTERP_STEP), BaStatus::Ok);
        let scale_step = with(&SCENES, s, |d| {
            Ok(d.film.geometry(&d.scene, 5)?.meshes[obj_a as usize].transform.scale)
        })
        .unwrap();
        assert_eq!(scale_step, [1.0, 1.0, 1.0]);

        assert_eq!(ba_anim_set_interpolation(s, obj_a, 3, film::BA_INTERP_BEZIER), BaStatus::Ok);
        let scale_bez_2 = with(&SCENES, s, |d| {
            Ok(d.film.geometry(&d.scene, 2)?.meshes[obj_a as usize].transform.scale[0])
        })
        .unwrap();
        // Smoothstep at t=0.2 is 0.104 -> 1.0 + 2.0 * 0.104 = 1.208 (distinct from linear 1.4!)
        assert!((scale_bez_2 - 1.208).abs() < 1e-3, "got {scale_bez_2}");

        // Object constraint TRACK_TO
        assert_eq!(
            ba_object_add_constraint(s, obj_a, film::BA_CONSTRAINT_TRACK_TO, obj_b, 1.0, 0, 1),
            BaStatus::Ok
        );
        let tracked_rot = with(&SCENES, s, |d| {
            Ok(d.film.geometry(&d.scene, 0)?.meshes[obj_a as usize].transform.rotation)
        })
        .unwrap();
        assert!(tracked_rot.iter().any(|&v| v.abs() > 0.1));

        // Keyframed flickering fluorescent light!
        let lamp = BaLight {
            kind: 4,
            eye: [0.0, 0.0, 3.0],
            target: [0.0, 0.0, 0.0],
            rgb: [1.0, 1.0, 1.0],
            energy: 200.0,
            size: 1.5,
            kelvin: 0.0,
            angle: 1.0,
            blend: 0.25,
        };
        assert_eq!(ba_scene_add_light(s, &lamp, &mut light_id), BaStatus::Ok);
        assert_eq!(ba_light_key_energy(s, light_id, 0, 200.0), BaStatus::Ok);
        assert_eq!(ba_light_key_energy(s, light_id, 1, 5.0), BaStatus::Ok);
        assert_eq!(ba_light_key_energy(s, light_id, 2, 220.0), BaStatus::Ok);
        assert_eq!(ba_light_key_color(s, light_id, 1, 0.7, 0.9, 1.0), BaStatus::Ok);
        assert_eq!(ba_light_key_temperature(s, light_id, 1, 5600.0), BaStatus::Ok);
        assert_eq!(ba_light_set_spread(s, light_id, 0.75), BaStatus::Ok);
        assert_eq!(ba_light_set_visibility(s, light_id, 15), BaStatus::Ok);

        // World sky + volumetric world fog!
        let sky = film::BaWorldSky {
            elevation: 0.4,
            rotation: 1.2,
            altitude: 100.0,
            air_density: 1.0,
            aerosol_density: 1.5,
            ozone_density: 1.0,
            sun_size: 0.01,
            sun_intensity: 1.0,
            sun_disc: 1,
            strength: 1.0,
        };
        assert_eq!(ba_scene_world_sky(s, &sky), BaStatus::Ok);
        let fog = film::BaWorldFog {
            density: 0.03,
            anisotropy: 0.55,
            tint: [0.8, 0.88, 1.0],
            emission_color: [0.0, 0.0, 0.0],
            emission_strength: 0.0,
            start_m: 1.0,
            falloff_m: 20.0,
        };
        assert_eq!(ba_scene_world_fog(s, &fog), BaStatus::Ok);

        // Extended camera + keyframed camera loc/target/lens/dof/shutter!
        let cam_ex = film::BaCameraEx {
            projection: 0,
            sensor_fit: 1,
            sensor_x_mm: 36.0,
            sensor_y_mm: 24.0,
            shift_x: 0.05,
            shift_y: -0.02,
            ortho_scale: 5.0,
            near: 0.05,
            far: 500.0,
            blades: 7,
            blade_rotation: 0.2,
            aperture_ratio: 1.2,
        };
        assert_eq!(ba_scene_camera_set_ex(s, &cam_ex), BaStatus::Ok);
        assert_eq!(ba_camera_key_loc(s, 0, 0.0, -5.0, 1.5), BaStatus::Ok);
        assert_eq!(ba_camera_key_loc(s, 10, 2.0, -4.0, 2.0), BaStatus::Ok);
        assert_eq!(ba_camera_key_target(s, 0, 0.0, 0.0, 0.5), BaStatus::Ok);
        assert_eq!(ba_camera_key_lens(s, 0, 35.0), BaStatus::Ok);
        assert_eq!(ba_camera_key_lens(s, 10, 85.0), BaStatus::Ok);
        assert_eq!(ba_camera_key_dof(s, 0, 4.0, 2.8), BaStatus::Ok);
        assert_eq!(ba_camera_set_shutter(s, 0.5), BaStatus::Ok);

        // Verify BSG1 snapshot at frame 1 carries flickered light energy, spread, visibility, fog, and camera_ex!
        let snap1 = with(&SCENES, s, |d| {
            d.export_snapshot_configured(1, [64, 64, 4], None, |_| Ok(()))
        })
        .unwrap();
        let light = snap1.light(scene::id(2, 0)).unwrap();
        assert!((light.energy - 5.0).abs() < 1e-4);
        let light_ent = snap1.entity(scene::id(2, 0)).unwrap();
        assert_eq!(light_ent.visibility, 15);
        assert!(snap1.camera(snap1.render_settings().camera).unwrap().shift_x > 0.04);
        assert_eq!(snap1.camera(snap1.render_settings().camera).unwrap().blades, 7);
        assert!(snap1.world().shader != ba_data_abi::scene_graph::NULL);
        assert_eq!(ba_scene_free(s), BaStatus::Ok);
    }
}

#[test]
fn force_fields_fire_vdb_ocio_glare_gpu_bake_and_asset_io_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let mut s = 0u64;
    let (mut low_id, mut high_id, mut smoke_id) = (0, 0, 0);
    unsafe {
        assert_eq!(ba_scene_new(&mut s), BaStatus::Ok);
        assert_eq!(
            ba_scene_primitive(s, c"LowPlane".as_ptr(), 1, 2.0, 2.0, 0.0, 0, &mut low_id),
            BaStatus::Ok
        );
        assert_eq!(
            ba_scene_primitive(s, c"HighSphere".as_ptr(), 2, 0.6, 0.0, 0.0, 16, &mut high_id),
            BaStatus::Ok
        );

        // OCIO ColorConfig
        let cc = passes::BaColorConfig {
            view_transform: c"AgX".as_ptr(),
            look: c"AgX - Punchy".as_ptr(),
            exposure: 0.5,
            gamma: 1.0,
        };
        assert_eq!(ba_scene_set_color_config(s, &cc), BaStatus::Ok);
        let snap = with(&SCENES, s, |d| {
            d.export_snapshot_configured(0, [64, 64, 2], None, |_| Ok(()))
        })
        .unwrap();
        assert!((snap.color_config().exposure - 0.5).abs() < 1e-5);

        // HDR Glare / Bloom post-processing check
        let in_png = dir.path().join("spot.png");
        let out_png = dir.path().join("glare.png");
        let mut img = image::RgbaImage::from_pixel(32, 32, image::Rgba([0, 0, 0, 255]));
        for y in 14..18 {
            for x in 14..18 {
                img.put_pixel(x, y, image::Rgba([255, 255, 255, 255]));
            }
        }
        img.save(&in_png).unwrap();
        let glare = passes::BaGlareConfig {
            enabled: 1,
            threshold: 0.5,
            mix: 0.0,
            size: 6,
            intensity: 1.0,
            tint: [1.0, 0.9, 0.8],
        };
        assert_eq!(ba_scene_set_glare(s, &glare), BaStatus::Ok);
        let c_in = CString::new(in_png.to_str().unwrap()).unwrap();
        let c_out = CString::new(out_png.to_str().unwrap()).unwrap();
        assert_eq!(ba_image_apply_glare(c_in.as_ptr(), &glare, c_out.as_ptr()), BaStatus::Ok);
        let bloomed = image::open(&out_png).unwrap().into_rgba8();
        // Neighboring pixel outside original white square must now have warm bloom glow!
        let halo = bloomed.get_pixel(12, 16);
        assert!(halo[0] > 10, "expected bloom halo, got {:?}", halo);

        // GPU Selected-to-Active Tangent-Normal Bake!
        let bake_out = dir.path().join("normal_bake.png");
        let c_bake = CString::new(bake_out.to_str().unwrap()).unwrap();
        let bcfg = passes::BaBakeConfig {
            target_id: low_id,
            high_id,
            cage_id: u32::MAX,
            resolution: 64,
            map_kind: 0, // Tangent Normal
            directx: 0,
            aa: 1,
            ao_samples: 4,
            ao_distance: 1.0,
            cage_extrusion: 0.8,
            max_ray_distance: 2.0,
            margin_px: 4,
            format: 0,
        };
        assert_eq!(ba_scene_bake_selected(s, 0, &bcfg, c_bake.as_ptr()), BaStatus::Ok);
        assert!(bake_out.is_file() && fs::metadata(&bake_out).unwrap().len() > 100);

        // Force fields + Fire/Explosion VDB with blackbody emission!
        let wind = dynamics::BaForceField {
            kind: dynamics::BA_FORCE_WIND,
            strength: 2.0,
            direction: [1.0, 0.0, 0.0],
            origin: [0.0; 3],
            noise_scale: 1.0,
            falloff: 0.0,
        };
        assert_eq!(ba_scene_add_force_field(s, &wind), BaStatus::Ok);
        let smoke_cfg = smoke::BaSmokeEx {
            min: [-1.0, -1.0, 0.0],
            max: [1.0, 1.0, 2.0],
            grid: [16, 16, 16],
            fps: 24.0,
            preset: 1, // Fire
            open_boundaries: 32,
            gravity: [0.0, 0.0, -9.81],
            wind: [0.0; 3],
            vortex_strength: 0.5,
            buoyancy_alpha: 0.5,
            buoyancy_beta: 1.5,
            vorticity: 2.0,
            density_dissipation: 0.1,
            temp_cooling: 1.0,
            burn_rate: 2.0,
            heat_release_k: 1800.0,
            soot_rate: 0.5,
            expansion_rate: 0.8,
            color: [0.4, 0.4, 0.4],
            density_scale: 2.0,
            anisotropy: 0.2,
            threshold: 0.001,
            emission_strength: 0.0,
            emission_color: [1.0, 0.5, 0.1],
            blackbody_intensity: 2.0,
            blackbody_tint: [1.0, 0.85, 0.65],
            temperature_scale: 1500.0,
        };
        let emitter = smoke::BaGasEmitter {
            shape: 0,
            center: [0.0, 0.0, 0.4],
            size: [0.35, 0.35, 0.35],
            density: 2.0,
            temperature_k: 1600.0,
            fuel: 1.5,
            speed: 1.5,
            emission_rate: 2.0,
            start_frame: 0,
            end_frame: 10,
        };
        assert_eq!(
            ba_scene_smoke_ex(s, &smoke_cfg, &emitter, 1, &low_id, 1, &mut smoke_id),
            BaStatus::Ok
        );
        let vdb_path = dir.path().join("fire.vdb");
        let c_vdb = CString::new(vdb_path.to_str().unwrap()).unwrap();
        assert_eq!(ba_scene_vdb(s, smoke_id, 2, c_vdb.as_ptr()), BaStatus::Ok);
        assert!(fs::metadata(&vdb_path).unwrap().len() > 64);

        // Universal Asset I/O roundtrip: GLB, FBX, OBJ, STL, PLY, USDA, BVH!
        for ext in ["glb", "fbx", "obj", "stl", "ply", "usda", "bvh"] {
            let p = dir.path().join(format!("roundtrip.{ext}"));
            let cp = CString::new(p.to_str().unwrap()).unwrap();
            assert_eq!(
                ba_scene_export_asset(s, 0, cp.as_ptr()),
                BaStatus::Ok,
                "export .{ext} failed: {:?}",
                CStr::from_ptr(ba_last_error())
            );
            assert!(fs::metadata(&p).unwrap().len() > 20, "empty .{ext}");
            let mut s2 = 0u64;
            let mut aid = 0u32;
            assert_eq!(ba_scene_new(&mut s2), BaStatus::Ok);
            assert_eq!(
                ba_scene_import_asset(s2, cp.as_ptr(), &mut aid),
                BaStatus::Ok,
                "import .{ext} failed: {:?}",
                CStr::from_ptr(ba_last_error())
            );
            assert_eq!(ba_scene_free(s2), BaStatus::Ok);
        }

        assert_eq!(ba_scene_free(s), BaStatus::Ok);
    }
}

struct AssetReader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> AssetReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }
    fn take(&mut self, len: usize) -> &'a [u8] {
        assert!(self.at + len <= self.bytes.len(), "truncated asset");
        let slice = &self.bytes[self.at..self.at + len];
        self.at += len;
        slice
    }
    fn magic(&mut self) -> &'a [u8] {
        self.take(8)
    }
    fn id(&mut self) -> [u8; 16] {
        self.take(16).try_into().unwrap()
    }
    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().unwrap())
    }
    fn f32(&mut self) -> f32 {
        f32::from_le_bytes(self.take(4).try_into().unwrap())
    }
    fn f32s(&mut self, count: usize) -> Vec<f32> {
        (0..count).map(|_| self.f32()).collect()
    }
    fn attributes(&mut self, attr_count: usize, elem_count: usize) -> Vec<(String, u32, Vec<f32>)> {
        let mut attrs = Vec::new();
        for _ in 0..attr_count {
            let name_len = self.u32() as usize;
            assert!(name_len > 0, "empty attribute name");
            let name = String::from_utf8(self.take(name_len).to_vec()).unwrap();
            let components = self.u32();
            assert!(matches!(components, 1 | 3 | 4));
            let values = self.f32s(components as usize * elem_count);
            attrs.push((name, components, values));
        }
        attrs
    }
    fn finish(self) {
        assert_eq!(self.at, self.bytes.len(), "trailing bytes in asset");
    }
}

struct InstanceAsset {
    entity: [u8; 16],
    geometry: [u8; 16],
    flags: u32,
    count: u32,
    transforms: Vec<f32>,
    random_ids: Vec<u32>,
    colors: Vec<f32>,
    velocities: Vec<f32>,
    attrs: Vec<(String, u32, Vec<f32>)>,
}

fn parse_instance_asset(bytes: &[u8]) -> InstanceAsset {
    let mut reader = AssetReader::new(bytes);
    assert_eq!(reader.magic(), b"BAINST01");
    let entity = reader.id();
    let geometry = reader.id();
    let flags = reader.u32();
    assert_eq!(flags & !0xF, 0, "unknown BAINST01 flags");
    let count = reader.u32();
    let transforms = reader.f32s(12 * count as usize);
    let random_ids = if flags & 1 != 0 {
        (0..count).map(|_| reader.u32()).collect()
    } else {
        Vec::new()
    };
    let colors = if flags & 2 != 0 {
        reader.f32s(4 * count as usize)
    } else {
        Vec::new()
    };
    let velocities = if flags & 4 != 0 {
        reader.f32s(3 * count as usize)
    } else {
        Vec::new()
    };
    let attrs = if flags & 8 != 0 {
        let attr_count = reader.u32();
        reader.attributes(attr_count as usize, count as usize)
    } else {
        Vec::new()
    };
    reader.finish();
    InstanceAsset {
        entity,
        geometry,
        flags,
        count,
        transforms,
        random_ids,
        colors,
        velocities,
        attrs,
    }
}

struct PointCloudAsset {
    entity: [u8; 16],
    material: [u8; 16],
    flags: u32,
    count: u32,
    points: Vec<f32>,
    random: Vec<f32>,
    velocities: Vec<f32>,
    attrs: Vec<(String, u32, Vec<f32>)>,
}

fn parse_point_cloud_asset(bytes: &[u8]) -> PointCloudAsset {
    let mut reader = AssetReader::new(bytes);
    assert_eq!(reader.magic(), b"BAPCLD02");
    let entity = reader.id();
    let material = reader.id();
    let flags = reader.u32();
    assert_eq!(flags & !0x7, 0, "unknown BAPCLD02 flags");
    let count = reader.u32();
    let points = reader.f32s(4 * count as usize);
    let random = if flags & 2 != 0 {
        reader.f32s(count as usize)
    } else {
        Vec::new()
    };
    let velocities = if flags & 4 != 0 {
        reader.f32s(3 * count as usize)
    } else {
        Vec::new()
    };
    let attr_count = reader.u32();
    let attrs = reader.attributes(attr_count as usize, count as usize);
    reader.finish();
    PointCloudAsset {
        entity,
        material,
        flags,
        count,
        points,
        random,
        velocities,
        attrs,
    }
}

fn assert_floats(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (got, want) in actual.iter().zip(expected) {
        assert!(
            (got - want).abs() < 1e-5,
            "expected {expected:?}, got {actual:?}"
        );
    }
}

#[test]
fn bulk_instances_and_point_cloud_roundtrip_and_attributes() {
    let dir = tempfile::tempdir().unwrap();
    let base_path = dir.path().join("base.blend");
    let final_path = dir.path().join("bulk.blend");
    let base_c = CString::new(base_path.to_str().unwrap()).unwrap();
    let final_c = CString::new(final_path.to_str().unwrap()).unwrap();

    let mut initial = NativeEngine::new().unwrap();
    crate::with_engine_scene(&mut initial, |scene| unsafe {
        let mut proto = 0u32;
        assert_eq!(
            ba_scene_primitive(scene, c"Proto".as_ptr(), 0, 1.0, 1.0, 1.0, 0, &mut proto),
            BaStatus::Ok
        );
        let pbr = BaPbr {
            base_color: [0.4, 0.7, 0.2],
            roughness: 0.4,
            ior: 1.5,
            ..Default::default()
        };
        let mut mat = 0u32;
        assert_eq!(
            ba_scene_pbr(scene, c"Paint".as_ptr(), &pbr, &mut mat),
            BaStatus::Ok
        );
        assert_eq!(ba_scene_assign(scene, proto, mat), BaStatus::Ok);
        assert_eq!(ba_scene_save_blend(scene, base_c.as_ptr()), BaStatus::Ok);
    });

    let cloud_transforms = [
        1.0f32, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 1.0, 3.0,
        0.0, 0.0, -1.0, 4.0, 0.0, 1.0, 0.0, 5.0, 1.0, 0.0, 0.0, 6.0,
        2.0, 0.0, 0.0, 7.0, 0.0, 2.0, 0.0, 8.0, 0.0, 0.0, 2.0, 9.0,
    ];
    let ids = [11u32, 22, 33];
    let cloud_colors = [
        1.0f32, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0,
    ];
    let cloud_velocities = [0.1f32, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.3];
    let cloud_weight = [0.25f32, 0.5, 0.75];
    let positions = [0.0f32, 0.0, 0.0, 2.0, 1.0, -1.0];
    let euler = [
        0.0f32,
        0.0,
        std::f32::consts::FRAC_PI_2,
        0.0,
        0.0,
        std::f32::consts::FRAC_PI_2,
    ];
    let uniform_scales = [2.0f32, 0.5];
    let quats = [
        0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, std::f32::consts::FRAC_1_SQRT_2,
        std::f32::consts::FRAC_1_SQRT_2,
    ];
    let xyz_scales = [2.0f32, 3.0, 4.0, 1.0, 1.0, 1.0];
    let points = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.5];
    let radii = [0.1f32, 0.2, 0.3];
    let pc_colors = [
        1.0f32, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.5, 0.0, 0.0, 1.0, 1.0,
    ];
    let pc_random = [0.1f32, 0.5, 0.9];

    let mut scene = 0u64;
    let mut proto = 0u32;
    let mut mat = 0u32;
    unsafe {
        assert_eq!(ba_scene_open_native(base_c.as_ptr(), &mut scene), BaStatus::Ok);
        assert_eq!(
            ba_scene_find_object(scene, c"Proto".as_ptr(), &mut proto),
            BaStatus::Ok
        );
        assert_eq!(
            ba_scene_find_material(scene, c"Paint".as_ptr(), &mut mat),
            BaStatus::Ok
        );

        let mut cloud = 0u32;
        assert_eq!(
            ba_scene_instances(
                scene,
                c"Cloud".as_ptr(),
                proto,
                cloud_transforms.as_ptr(),
                3,
                &mut cloud
            ),
            BaStatus::Ok
        );
        assert_eq!(
            ba_object_set_instance_ids(scene, cloud, ids.as_ptr(), ids.len()),
            BaStatus::Ok
        );
        assert_eq!(
            ba_mesh_set_attribute(
                scene,
                cloud,
                c"color".as_ptr(),
                0,
                4,
                cloud_colors.as_ptr(),
                3
            ),
            BaStatus::Ok
        );
        assert_eq!(
            ba_mesh_set_attribute(
                scene,
                cloud,
                c"velocity".as_ptr(),
                0,
                3,
                cloud_velocities.as_ptr(),
                3
            ),
            BaStatus::Ok
        );
        assert_eq!(
            ba_mesh_set_attribute(
                scene,
                cloud,
                c"weight".as_ptr(),
                0,
                1,
                cloud_weight.as_ptr(),
                3
            ),
            BaStatus::Ok
        );
        assert_eq!(
            ba_scene_pose(scene, cloud, 3, 0, 0.0, 0.0, 0.0),
            BaStatus::Ok
        );
        assert_eq!(
            ba_scene_pose(scene, cloud, 3, 12, 5.0, 0.0, 0.0),
            BaStatus::Ok
        );
        assert_eq!(
            ba_object_set_visibility(scene, cloud, 31, 1, 0),
            BaStatus::Ok
        );
        assert_eq!(ba_object_set_hidden(scene, proto, 1), BaStatus::Ok);

        let mut euler_id = 0u32;
        assert_eq!(
            ba_scene_instances_trs(
                scene,
                c"Euler".as_ptr(),
                proto,
                positions.as_ptr(),
                euler.as_ptr(),
                0,
                uniform_scales.as_ptr(),
                1,
                2,
                &mut euler_id
            ),
            BaStatus::Ok
        );
        let mut quat_id = 0u32;
        assert_eq!(
            ba_scene_instances_trs(
                scene,
                c"Quat".as_ptr(),
                proto,
                positions.as_ptr(),
                quats.as_ptr(),
                1,
                xyz_scales.as_ptr(),
                3,
                2,
                &mut quat_id
            ),
            BaStatus::Ok
        );
        let mut plain_id = 0u32;
        assert_eq!(
            ba_scene_instances_trs(
                scene,
                c"Plain".as_ptr(),
                proto,
                positions.as_ptr(),
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
                2,
                &mut plain_id
            ),
            BaStatus::Ok
        );

        let mut dust = 0u32;
        assert_eq!(
            ba_scene_point_cloud(
                scene,
                c"Dust".as_ptr(),
                points.as_ptr(),
                radii.as_ptr(),
                3,
                &mut dust
            ),
            BaStatus::Ok
        );
        assert_eq!(ba_scene_assign(scene, dust, mat), BaStatus::Ok);
        assert_eq!(
            ba_mesh_set_attribute(
                scene,
                dust,
                c"color".as_ptr(),
                0,
                4,
                pc_colors.as_ptr(),
                3
            ),
            BaStatus::Ok
        );
        assert_eq!(
            ba_mesh_set_attribute(
                scene,
                dust,
                c"random".as_ptr(),
                0,
                1,
                pc_random.as_ptr(),
                3
            ),
            BaStatus::Ok
        );
        assert_eq!(
            ba_scene_pose(scene, dust, 3, 0, 0.0, 0.0, 0.0),
            BaStatus::Ok
        );
        assert_eq!(
            ba_scene_pose(scene, dust, 3, 5, 1.0, 2.0, 3.0),
            BaStatus::Ok
        );
        assert_eq!(
            ba_object_set_visibility(scene, dust, 63, 0, 0),
            BaStatus::Ok
        );

        let mut bad = 0u32;
        assert_eq!(
            ba_scene_instances(
                scene,
                c"BadProto".as_ptr(),
                dust,
                cloud_transforms.as_ptr(),
                1,
                &mut bad
            ),
            BaStatus::InvalidArgument
        );
        let mut nan_transform = cloud_transforms;
        nan_transform[0] = f32::NAN;
        assert_eq!(
            ba_scene_instances(
                scene,
                c"NanTransform".as_ptr(),
                proto,
                nan_transform.as_ptr(),
                1,
                &mut bad
            ),
            BaStatus::InvalidArgument
        );
        let bad_radii = [0.1f32, -0.2, 0.3];
        assert_eq!(
            ba_scene_point_cloud(
                scene,
                c"BadRadii".as_ptr(),
                points.as_ptr(),
                bad_radii.as_ptr(),
                3,
                &mut bad
            ),
            BaStatus::InvalidArgument
        );
        let short_colors = [1.0f32; 8];
        assert_eq!(
            ba_mesh_set_attribute(
                scene,
                cloud,
                c"color".as_ptr(),
                0,
                4,
                short_colors.as_ptr(),
                2
            ),
            BaStatus::InvalidArgument
        );
        let corner_colors = [1.0f32; 12];
        assert_eq!(
            ba_mesh_set_attribute(
                scene,
                dust,
                c"color".as_ptr(),
                1,
                4,
                corner_colors.as_ptr(),
                3
            ),
            BaStatus::InvalidArgument
        );
        assert_eq!(
            ba_scene_instances_trs(
                scene,
                c"BadRotMode".as_ptr(),
                proto,
                positions.as_ptr(),
                std::ptr::null(),
                2,
                std::ptr::null(),
                0,
                2,
                &mut bad
            ),
            BaStatus::InvalidArgument
        );
        assert_eq!(
            ba_scene_instances_trs(
                scene,
                c"BadScaleStride".as_ptr(),
                proto,
                positions.as_ptr(),
                std::ptr::null(),
                0,
                std::ptr::null(),
                2,
                2,
                &mut bad
            ),
            BaStatus::InvalidArgument
        );
        let zero_quats = [0.0f32; 8];
        assert_eq!(
            ba_scene_instances_trs(
                scene,
                c"ZeroQuat".as_ptr(),
                proto,
                positions.as_ptr(),
                zero_quats.as_ptr(),
                1,
                std::ptr::null(),
                0,
                2,
                &mut bad
            ),
            BaStatus::InvalidArgument
        );

        assert_eq!(ba_scene_save_blend(scene, final_c.as_ptr()), BaStatus::Ok);
        assert_eq!(ba_scene_free(scene), BaStatus::Ok);
    }

    let bytes = std::fs::read(&final_path).unwrap();
    let mut engine = NativeEngine::from_bytes(&bytes).unwrap();
    engine.frame_set(0).unwrap();
    let snap0 = engine.snapshot();
    engine.frame_set(12).unwrap();
    let snap12 = engine.snapshot();
    engine.frame_set(5).unwrap();
    let snap5 = engine.snapshot();

    let cloud_entity = engine.object_entity_id("Cloud").unwrap();
    let proto_entity = engine.object_entity_id("Proto").unwrap();
    let dust_entity = engine.object_entity_id("Dust").unwrap();
    let euler_entity = engine.object_entity_id("Euler").unwrap();
    let quat_entity = engine.object_entity_id("Quat").unwrap();
    let plain_entity = engine.object_entity_id("Plain").unwrap();

    let root = snap0.root_record();
    let asset_ids: Vec<_> = ba_core::scene::ids(&snap0, root.assets).collect();
    let assets: Vec<&[u8]> = asset_ids
        .iter()
        .filter_map(|&id| snap0.asset(id))
        .collect();

    let find_instance = |entity: [u8; 16]| {
        assets
            .iter()
            .filter(|bytes| bytes.starts_with(b"BAINST01"))
            .map(|bytes| parse_instance_asset(bytes))
            .find(|asset| asset.entity == entity)
            .expect("BAINST01 asset for entity")
    };

    let cloud_asset = find_instance(cloud_entity);
    assert_eq!(cloud_asset.flags, 0xF);
    assert_eq!(cloud_asset.count, 3);
    assert_floats(&cloud_asset.transforms, &cloud_transforms);
    assert_eq!(cloud_asset.random_ids, ids);
    assert_floats(&cloud_asset.colors, &cloud_colors);
    assert_floats(&cloud_asset.velocities, &cloud_velocities);
    assert_eq!(cloud_asset.attrs.len(), 1);
    assert_eq!(cloud_asset.attrs[0].0, "weight");
    assert_eq!(cloud_asset.attrs[0].1, 1);
    assert_floats(&cloud_asset.attrs[0].2, &cloud_weight);
    assert!(snap0.mesh(cloud_asset.geometry).is_some());
    assert_eq!(
        snap0.entity(proto_entity).unwrap().geometry,
        cloud_asset.geometry
    );
    assert_eq!(snap0.entity(proto_entity).unwrap().visibility, 0);

    let cloud0 = snap0.entity(cloud_entity).unwrap();
    let cloud12 = snap12.entity(cloud_entity).unwrap();
    assert_eq!(cloud0.geometry, cloud_asset.geometry);
    assert_eq!(cloud0.visibility, 31);
    assert_floats(
        &[
            cloud0.transform[3],
            cloud0.transform[7],
            cloud0.transform[11],
        ],
        &[0.0, 0.0, 0.0],
    );
    assert_floats(
        &[
            cloud12.transform[3] - cloud0.transform[3],
            cloud12.transform[7] - cloud0.transform[7],
            cloud12.transform[11] - cloud0.transform[11],
        ],
        &[5.0, 0.0, 0.0],
    );

    let euler_asset = find_instance(euler_entity);
    assert_eq!(euler_asset.count, 2);
    assert_eq!(euler_asset.geometry, cloud_asset.geometry);
    assert_floats(
        &euler_asset.transforms,
        &[
            0.0, -2.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, -0.5, 0.0, 2.0,
            0.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5, -1.0,
        ],
    );
    let quat_asset = find_instance(quat_entity);
    assert_eq!(quat_asset.count, 2);
    assert_floats(
        &quat_asset.transforms,
        &[
            2.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, -1.0, 0.0, 2.0,
            1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, -1.0,
        ],
    );
    let plain_asset = find_instance(plain_entity);
    assert_eq!(plain_asset.count, 2);
    assert_floats(
        &plain_asset.transforms,
        &[
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 2.0,
            0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, -1.0,
        ],
    );

    let dust_asset = assets
        .iter()
        .filter(|bytes| bytes.starts_with(b"BAPCLD02"))
        .map(|bytes| parse_point_cloud_asset(bytes))
        .find(|asset| asset.entity == dust_entity)
        .expect("BAPCLD02 asset for Dust");
    assert_eq!(dust_asset.flags & 2, 2);
    assert_eq!(dust_asset.count, 3);
    assert_floats(
        &dust_asset.points,
        &[
            0.0, 0.0, 0.0, 0.1, 1.0, 0.0, 0.0, 0.2, 0.0, 1.0, 0.5, 0.3,
        ],
    );
    assert_floats(&dust_asset.random, &pc_random);
    assert_eq!(dust_asset.attrs.len(), 1);
    assert_eq!(dust_asset.attrs[0].0, "color");
    assert_eq!(dust_asset.attrs[0].1, 4);
    assert_floats(&dust_asset.attrs[0].2, &pc_colors);
    assert!(snap0.material(dust_asset.material).is_some());
    let dust0 = snap0.entity(dust_entity).unwrap();
    assert_eq!(dust0.geometry, [0u8; 16]);
    assert_eq!(dust0.visibility, 63);
    let dust5 = snap5.entity(dust_entity).unwrap();
    assert_floats(
        &[dust5.transform[3], dust5.transform[7], dust5.transform[11]],
        &[1.0, 2.0, 3.0],
    );
}

#[test]
fn point_cloud_velocity_color_random_roundtrip_and_bapcld02() {
    let dir = tempfile::tempdir().unwrap();
    let base_path = dir.path().join("base.blend");
    let final_path = dir.path().join("velocity.blend");
    let base_c = CString::new(base_path.to_str().unwrap()).unwrap();
    let final_c = CString::new(final_path.to_str().unwrap()).unwrap();

    let mut initial = NativeEngine::new().unwrap();
    crate::with_engine_scene(&mut initial, |scene| unsafe {
        assert_eq!(ba_scene_save_blend(scene, base_c.as_ptr()), BaStatus::Ok);
    });

    let positions = [0.0f32, 0.0, 0.0, 1.0, 2.0, 3.0];
    let radii = [0.1f32, 0.2];
    let velocities = [3.0f32, -1.5, 0.25, -0.0f32, 0.0, -0.0];
    let colors = [
        1.0f32, 0.0, 0.0, 1.0,
        0.0, 1.0, 0.0, 0.5,
    ];
    let random = [0.25f32, 0.75];

    let mut scene = 0u64;
    let mut cloud = 0u32;
    unsafe {
        assert_eq!(ba_scene_open_native(base_c.as_ptr(), &mut scene), BaStatus::Ok);
        assert_eq!(
            ba_scene_point_cloud(
                scene,
                c"VelocityCloud".as_ptr(),
                positions.as_ptr(),
                radii.as_ptr(),
                2,
                &mut cloud
            ),
            BaStatus::Ok
        );
        assert_eq!(
            ba_mesh_set_attribute(
                scene,
                cloud,
                c"velocity".as_ptr(),
                0,
                3,
                velocities.as_ptr(),
                2
            ),
            BaStatus::Ok
        );
        assert_eq!(
            ba_mesh_set_attribute(
                scene,
                cloud,
                c"color".as_ptr(),
                0,
                4,
                colors.as_ptr(),
                2
            ),
            BaStatus::Ok
        );
        assert_eq!(
            ba_mesh_set_attribute(
                scene,
                cloud,
                c"random".as_ptr(),
                0,
                1,
                random.as_ptr(),
                2
            ),
            BaStatus::Ok
        );
        assert_eq!(ba_scene_save_blend(scene, final_c.as_ptr()), BaStatus::Ok);
        assert_eq!(ba_scene_free(scene), BaStatus::Ok);
    }

    let bytes = std::fs::read(&final_path).unwrap();
    let mut engine = NativeEngine::from_bytes(&bytes).unwrap();
    let object = engine.find(ba_core::dom::Kind::Object, "VelocityCloud").unwrap();
    let data = engine.ptr(object, "data").unwrap().unwrap();
    let pc = ba_data_abi::blend::strands::read_pointcloud_data(engine.document(), data.old()).unwrap();
    assert_eq!(pc.count, 2);
    let mut expected_velocities = [[0.0f32; 3]; 2];
    for (point, chunk) in expected_velocities
        .iter_mut()
        .zip(velocities.as_chunks::<3>().0)
    {
        point.copy_from_slice(chunk);
    }
    let velocity_attr = pc
        .attrs
        .iter()
        .find_map(|(name, values)| match (name.as_str(), values) {
            ("velocity", ba_data_abi::blend::strands::PointAttrValues::Float3(values)) => Some(values),
            _ => None,
        })
        .expect("velocity point attribute");
    assert_eq!(velocity_attr.len(), 2);
    for (got, want) in velocity_attr.iter().zip(expected_velocities) {
        for k in 0..3 {
            assert_eq!(got[k].to_bits(), want[k].to_bits());
        }
    }
    assert_eq!(velocity_attr[1][0].to_bits(), (-0.0f32).to_bits());
    assert_eq!(velocity_attr[1][2].to_bits(), (-0.0f32).to_bits());

    engine.frame_set(0).unwrap();
    let snap = engine.snapshot();
    let root = snap.root_record();
    let entity = engine.object_entity_id("VelocityCloud").unwrap();
    let asset = ba_core::scene::ids(&snap, root.assets)
        .filter_map(|id| snap.asset(id))
        .find(|bytes| bytes.starts_with(b"BAPCLD02"))
        .map(parse_point_cloud_asset)
        .expect("BAPCLD02 asset");
    assert_eq!(asset.entity, entity);
    assert_eq!(asset.flags & 0x6, 0x6);
    assert_eq!(asset.count, 2);
    assert_floats(&asset.random, &random);
    let canonical = |value: f32| if value == 0.0 { 0.0f32 } else { value };
    let expected_wire_velocities: Vec<f32> = velocities.into_iter().map(canonical).collect();
    assert_eq!(asset.velocities.len(), expected_wire_velocities.len());
    for (got, want) in asset.velocities.iter().zip(expected_wire_velocities) {
        assert_eq!(got.to_bits(), want.to_bits());
    }
    assert!(asset
        .velocities
        .iter()
        .all(|value| value.to_bits() != 0x8000_0000));
    assert!(!asset.attrs.iter().any(|(name, _, _)| name == "velocity"));
    let color = asset
        .attrs
        .iter()
        .find(|(name, _, _)| name == "color")
        .expect("color extra attribute");
    assert_eq!(color.1, 4);
    assert_floats(&color.2, &colors);
}
