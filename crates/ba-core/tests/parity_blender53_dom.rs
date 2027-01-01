//! Regression tests verifying Blender 5.3.0 parity across DOM creation defaults,
//! ID lifecycle, transforms, and property mappings.

use ba_core::dom::{Kind, NativeEngine, ResetSpec};
use serde_json::json;
use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI};

fn factory() -> NativeEngine {
    let bytes = ResetSpec {
        factory: true,
        ..Default::default()
    }
    .encode()
    .expect("encode factory");
    NativeEngine::from_bytes(&bytes).expect("open factory")
}

fn approx(a: f32, b: f32, eps: f32) -> bool {
    (a - b).abs() <= eps
}

#[test]
fn f_a04_b02_light_creation_defaults() {
    let mut e = NativeEngine::new().unwrap();
    let l = e.create(Kind::Light, "L").unwrap();
    let v = e.value(l).unwrap();
    assert_eq!(v.float("diff_fac"), 1.0);
    assert_eq!(v.float("spec_fac"), 1.0);
    assert_eq!(v.float("transmission_fac"), 1.0);
    assert_eq!(v.float("volume_fac"), 1.0);
    assert_eq!(v.float("shadow_jitter_overblur"), 10.0);
    assert_eq!(v.float("energy"), 10.0);
    assert_eq!(v.float("energy_new"), 10.0);
    assert_eq!(v.float("radius"), 0.0);
    assert!(approx(v.float("spotsize"), FRAC_PI_4, 1e-6), "spotsize={}", v.float("spotsize"));
    assert_eq!(v.int("area_shape"), 0);
    assert_eq!(v.float("area_size"), 0.25);
    assert_eq!(v.float("area_sizey"), 0.25);
}

#[test]
fn f_a06_b05_c04_scene_creation_defaults() {
    let mut e = NativeEngine::new().unwrap();
    let sc = e.create(Kind::Scene, "NewScene").unwrap();
    let v = e.value(sc).unwrap();
    let master = v.follow("master_collection").expect("master collection");
    assert_eq!(master.int("id.flag") & 1024, 1024, "ID_FLAG_EMBEDDED_DATA");
    assert_eq!(v.string("r.engine"), "BLENDER_EEVEE");
    assert_eq!(v.int("r.frame_step"), 1);
    assert_eq!(v.int("r.framapto"), 100);
    assert_eq!(v.int("r.images"), 100);
    assert_eq!(v.float("r.gauss"), 1.5);
    assert_eq!(v.float("r.dither_intensity"), 1.0);
    assert_eq!(v.float("r.blurfac"), 0.5);
    assert_eq!(v.float("r.border.xmin"), 0.0);
    assert_eq!(v.float("r.border.ymin"), 0.0);
    assert_eq!(v.float("r.border.xmax"), 1.0);
    assert_eq!(v.float("r.border.ymax"), 1.0);
    assert_eq!(v.int("r.im_format.imtype"), 17);
    assert_eq!(v.int("r.im_format.planes"), 32);
    assert_eq!(v.int("r.im_format.depth"), 2);
    assert_eq!(v.int("r.im_format.quality"), 90);
    assert_eq!(v.int("r.im_format.compress"), 15);
    assert_eq!(v.int("r.scemode"), 4_194_385);
    assert_eq!(v.int("r.mode"), 268_435_456);
    assert_eq!(v.int("unit.system"), 1);
    assert_eq!(v.int("eevee.taa_render_samples"), 64);
    assert_eq!(v.int("eevee.taa_samples"), 16);
    assert_eq!(v.float("view_settings.temperature"), 6500.0);
    assert_eq!(v.float("view_settings.tint"), 10.0);
    assert_eq!(v.int("r.mblur_shutter_curve.flag"), 17);
    assert_ne!(v.ptr("r.mblur_shutter_curve.cm.curve"), 0);
    assert_eq!(e.get_json(sc, "render.bake.normal_r").unwrap(), json!("POS_X"));
    assert_eq!(e.get_json(sc, "render.bake.normal_g").unwrap(), json!("POS_Y"));
    assert_eq!(e.get_json(sc, "render.bake.normal_b").unwrap(), json!("POS_Z"));
}

#[test]
fn f_a07_collection_flag_not_master() {
    let mut e = NativeEngine::new().unwrap();
    let c = e.create(Kind::Collection, "Props").unwrap();
    assert_eq!(e.value(c).unwrap().int("flag"), 0);
    assert_eq!(e.value(c).unwrap().int("color_tag"), -1);
}

#[test]
fn f_a08_b21_material_and_world_defaults() {
    let mut e = NativeEngine::new().unwrap();
    let m = e.create(Kind::Material, "NewMat").unwrap();
    {
        let mv = e.value(m).unwrap();
        assert!(approx(mv.float("roughness"), 0.4, 1e-6));
        assert!(approx(mv.float("alpha_threshold"), 0.5, 1e-6));
        assert_eq!(mv.int("flag"), 0);
        assert_eq!(mv.int("blend_method"), 0);
        assert_eq!(mv.int("use_nodes"), 1);
        assert_ne!(mv.ptr("nodetree"), 0);
    }
    assert_eq!(e.get_json(m, "use_nodes").unwrap(), json!(true));

    let w = e.create(Kind::World, "NewWorld").unwrap();
    {
        let wv = e.value(w).unwrap();
        assert!(approx(wv.float("horr"), 0.05, 1e-6));
        assert!(approx(wv.float("horg"), 0.05, 1e-6));
        assert!(approx(wv.float("horb"), 0.05, 1e-6));
        assert_eq!(wv.int("use_nodes"), 1);
        assert_ne!(wv.ptr("nodetree"), 0);
    }
    assert_eq!(e.get_json(w, "use_nodes").unwrap(), json!(true));
}

#[test]
fn f_a09_b01_camera_object_mesh_armature_defaults() {
    let mut e = NativeEngine::new().unwrap();
    let cam = e.create(Kind::Camera, "NewCam").unwrap();
    {
        let cv = e.value(cam).unwrap();
        assert_eq!(cv.float("clipend"), 1000.0);
        assert_eq!(cv.float("dof.focus_distance"), 10.0);
        assert!(approx(cv.float("dof.aperture_fstop"), 2.8, 1e-6));
        assert_eq!(cv.float("dof.aperture_ratio"), 1.0);
    }
    let ob = e.create(Kind::Object, "NewObj").unwrap();
    {
        let ov = e.value(ob).unwrap();
        assert_eq!(ov.floats::<2>("ima_ofs"), [-0.5, -0.5]);
        assert_eq!(ov.float("dupfacesca"), 1.0);
        assert_eq!(ov.floats::<3>("dsize"), [0.0, 0.0, 0.0]);
        assert_eq!(ov.floats::<3>("dscale"), [1.0, 1.0, 1.0]);
        assert!(approx(ov.float("shadow_terminator_geometry_offset"), 0.1, 1e-6));
        assert_eq!(ov.float("shadow_terminator_shading_offset"), 0.0);
        assert_eq!(ov.float("parent_bone_head_tail_factor"), 1.0);
    }
    let me = e.create(Kind::Mesh, "NewMesh").unwrap();
    {
        let mv = e.value(me).unwrap();
        assert_eq!(mv.int("flag"), 16640);
        assert_eq!(mv.int("texflag"), 1);
    }
    let arm = e.create(Kind::Armature, "NewArm").unwrap();
    assert_eq!(e.value(arm).unwrap().float("axes_position"), 0.0);
}

#[test]
fn a_new_object_parented_to_a_bone_sits_at_its_tail() {
    let mut e = factory();
    let arm = e.create(Kind::Armature, "Rig").unwrap();
    e.create_bone(arm, "Bone", [0.0; 3], [0.0, 0.0, 2.0], None)
        .unwrap();
    let rig = e.create_object("Rig", Some(arm)).unwrap();
    e.ensure_object_pose(rig).unwrap();
    let child = e.create_object("Child", None).unwrap();
    e.set_ptr(child, "parent", Some(rig)).unwrap();
    e.set_json(child, "parent_type", json!("BONE")).unwrap();
    e.set_json(child, "parent_bone", json!("Bone")).unwrap();
    let world = e.get_json(child, "matrix_world").unwrap();
    let z = world[14].as_f64().unwrap() as f32;
    assert!(approx(z, 2.0, 1e-5), "z={z}");
}

#[test]
fn f_a10_constraint_mute_bit_9() {
    let mut e = NativeEngine::new().unwrap();
    let ob = e.create_object("O", None).unwrap();
    let c = e.create_constraint(ob, "LIMIT_LOCATION", "Lim").unwrap();
    assert_eq!(e.get_json(c, "mute").unwrap(), json!(false));
    e.set_json(c, "mute", json!(true)).unwrap();
    let flag = e.value(c).unwrap().int("flag");
    assert_eq!(flag & (1 << 9), 1 << 9, "CONSTRAINT_OFF is bit 9, got {flag:#x}");
    assert_eq!(flag & (1 << 10), 0, "bit 10 must remain clear");
    assert_eq!(e.get_json(c, "mute").unwrap(), json!(true));
}

#[test]
fn f_a22_c10_shape_key_add_and_child_name_dedup() {
    let mut e = factory();
    let cube = e.find(Kind::Object, "Cube").unwrap();
    let k0 = e.shape_key_add(cube, "Key", false).unwrap();
    let k1 = e.shape_key_add(cube, "Key", false).unwrap();
    let k2 = e.shape_key_add(cube, "Smile", false).unwrap();
    let k3 = e.shape_key_add(cube, "Smile", false).unwrap();
    let k4 = e.shape_key_add(cube, "Smile.001", false).unwrap();
    let names: Vec<String> = [k0, k1, k2, k3, k4]
        .iter()
        .map(|&h| e.value(h).unwrap().string("name").to_owned())
        .collect();
    assert_eq!(names, vec!["Key", "Key.001", "Smile", "Smile.001", "Smile.002"]);
    for &h in &[k0, k1, k2] {
        let v = e.value(h).unwrap();
        assert_eq!(v.int("type"), 0, "KEY_LINEAR");
        assert_eq!(v.float("curval"), 1.0);
    }
    let g1 = e.vertex_group_new(cube, "G.001").unwrap();
    let g2 = e.vertex_group_new(cube, "G.001").unwrap();
    assert_eq!(e.value(g1).unwrap().string("name"), "G.001");
    assert_eq!(e.value(g2).unwrap().string("name"), "G.002");
}

#[test]
fn f_b11_curve_mapping_extend_flag() {
    let mut e = NativeEngine::new().unwrap();
    let m = e.create(Kind::Material, "M").unwrap();
    let tree = e.ensure_node_tree(m, "Shader Nodetree").unwrap();
    let node = e.create_node(tree, "ShaderNodeRGBCurve", "RC").unwrap();
    e.init_curve_mapping(node, 4, 0.0, 1.0).unwrap();
    let cm = e.value(node).unwrap().follow("storage").unwrap();
    assert_eq!(cm.int("flag") & 17, 17, "CUMA_DO_CLIP | CUMA_EXTEND_EXTRAPOLATE");
    let (clip, ext, curves) = e.read_curve_mapping(node).unwrap();
    assert!(clip);
    assert_eq!(ext, "EXTRAPOLATED");
    e.write_curve_mapping(node, true, "HORIZONTAL", &curves).unwrap();
    let cm = e.value(node).unwrap().follow("storage").unwrap();
    assert_eq!(cm.int("flag") & 16, 0);
    assert_eq!(cm.int("flag") & 2, 0);
    let (_, ext2, _) = e.read_curve_mapping(node).unwrap();
    assert_eq!(ext2, "HORIZONTAL");
}

#[test]
fn f_c02_constraint_creation_defaults() {
    let mut e = NativeEngine::new().unwrap();
    let ob = e.create_object("O", None).unwrap();
    let check = |e: &mut NativeEngine, kind: &str| e.create_constraint(ob, kind, kind).unwrap();
    let tt = check(&mut e, "TRACK_TO");
    assert_eq!(e.value(tt).unwrap().follow("data").unwrap().int("reserved1"), 5);
    assert_eq!(e.value(tt).unwrap().follow("data").unwrap().int("reserved2"), 1);
    let fp = check(&mut e, "FOLLOW_PATH");
    assert_eq!(e.value(fp).unwrap().follow("data").unwrap().int("trackflag"), 1);
    assert_eq!(e.value(fp).unwrap().follow("data").unwrap().int("upflag"), 2);
    let lt = check(&mut e, "LOCKED_TRACK");
    assert_eq!(e.value(lt).unwrap().follow("data").unwrap().int("trackflag"), 1);
    assert_eq!(e.value(lt).unwrap().follow("data").unwrap().int("lockflag"), 2);
    let st = check(&mut e, "STRETCH_TO");
    {
        let d = e.value(st).unwrap().follow("data").unwrap();
        assert_eq!(d.int("plane"), 1);
        assert_eq!(d.float("bulge"), 1.0);
        assert_eq!(d.float("bulge_min"), 1.0);
        assert_eq!(d.float("bulge_max"), 1.0);
    }
    let fl = check(&mut e, "FLOOR");
    assert_eq!(e.value(fl).unwrap().follow("data").unwrap().int("minmaxflag"), 2);
    let mv = check(&mut e, "MAINTAIN_VOLUME");
    {
        let d = e.value(mv).unwrap().follow("data").unwrap();
        assert_eq!(d.int("flag"), 1);
        assert_eq!(d.float("volume"), 1.0);
    }
    let sw = check(&mut e, "SHRINKWRAP");
    {
        let d = e.value(sw).unwrap().follow("data").unwrap();
        assert_eq!(d.int("projAxis"), 2);
        assert_eq!(d.int("projAxisSpace"), 1);
    }
    let ac = check(&mut e, "ACTION");
    {
        let d = e.value(ac).unwrap().follow("data").unwrap();
        assert_eq!(d.int("type"), 20);
        assert_eq!(d.int("mix_mode"), 1);
    }
    let co = check(&mut e, "CHILD_OF");
    assert_eq!(e.value(co).unwrap().follow("data").unwrap().int("flag"), 1023);
}

#[test]
fn f_c13_bone_and_pose_bone_defaults() {
    let mut e = NativeEngine::new().unwrap();
    let arm = e.create(Kind::Armature, "A").unwrap();
    let b = e.create_bone(arm, "B0", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], None).unwrap();
    {
        let bv = e.value(b).unwrap();
        assert_eq!(bv.float("dist"), 0.25);
        assert_eq!(bv.float("weight"), 1.0);
        assert!(approx(bv.float("rad_head"), 0.1, 1e-6));
        assert!(approx(bv.float("rad_tail"), 0.05, 1e-6));
        assert!(approx(bv.float("xwidth"), 0.1, 1e-6));
        assert!(approx(bv.float("zwidth"), 0.1, 1e-6));
        assert_eq!(bv.float("ease1"), 1.0);
        assert_eq!(bv.float("ease2"), 1.0);
        assert_eq!(bv.floats::<3>("scale_in"), [1.0, 1.0, 1.0]);
        assert_eq!(bv.floats::<3>("scale_out"), [1.0, 1.0, 1.0]);
    }
    let ob = e.create_object("AO", Some(arm)).unwrap();
    let pose = e.ensure_object_pose(ob).unwrap().expect("pose");
    let pv = e.value(pose).unwrap();
    let ch = pv.list("chanbase").next().expect("pose channel");
    assert_eq!(ch.floats::<3>("scale_in"), [1.0, 1.0, 1.0]);
    assert_eq!(ch.floats::<3>("scale_out"), [1.0, 1.0, 1.0]);
    let lmin = ch.floats::<3>("limitmin");
    let lmax = ch.floats::<3>("limitmax");
    for i in 0..3 {
        assert!(approx(lmin[i], -PI, 1e-5));
        assert!(approx(lmax[i], PI, 1e-5));
    }
}

#[test]
fn f_a01_remove_unlinking_object_data_removes_owner_object() {
    let mut e = NativeEngine::new().unwrap();
    let me = e.create(Kind::Mesh, "MeRm").unwrap();
    let ob = e.create_object("ObRm", Some(me)).unwrap();
    e.remove_unlinking(me).unwrap();
    assert!(e.find(Kind::Object, "ObRm").is_err());
    assert!(e.value(ob).is_err());

    let cam = e.create(Kind::Camera, "CamRm").unwrap();
    let _ob_cam = e.create_object("ObCamRm", Some(cam)).unwrap();
    e.remove_unlinking(cam).unwrap();
    assert!(e.find(Kind::Object, "ObCamRm").is_err());
}

#[test]
fn f_a02_copy_id_clones_mesh_shape_keys() {
    let mut e = factory();
    let cube = e.find(Kind::Object, "Cube").unwrap();
    let me = e.ptr(cube, "data").unwrap().unwrap();
    e.shape_key_add(cube, "Basis", false).unwrap();
    let orig_key = e.value(me).unwrap().ptr("key");
    assert_ne!(orig_key, 0);
    let me2 = e.copy_id(me).unwrap();
    let copy_key = e.value(me2).unwrap().ptr("key");
    assert_ne!(copy_key, 0);
    assert_ne!(copy_key, orig_key, "copied mesh must not alias Key");
    let copy_key_from = e.value(me2).unwrap().follow("key").unwrap().ptr("from");
    assert_eq!(copy_key_from, me2.old());
    e.remove(me2).unwrap();
    assert!(e.value(me).unwrap().follow("key").is_some(), "original Key must survive");
}

#[test]
fn f_a05_rotation_axis_angle_order() {
    let mut e = NativeEngine::new().unwrap();
    let ob = e.create_object("AA", None).unwrap();
    assert_eq!(e.get_json(ob, "rotation_axis_angle").unwrap(), json!([0.0, 0.0, 1.0, 0.0]));
    e.set_json(ob, "rotation_mode", json!("AXIS_ANGLE")).unwrap();
    e.set_json(ob, "rotation_axis_angle", json!([FRAC_PI_2, 0.0, 0.0, 1.0])).unwrap();
    let mw = e.get_json(ob, "matrix_world").unwrap();
    let arr = mw.as_array().unwrap();
    let c0 = [
        arr[0].as_f64().unwrap() as f32,
        arr[1].as_f64().unwrap() as f32,
        arr[2].as_f64().unwrap() as f32,
    ];
    assert!(approx(c0[0], 0.0, 1e-5) && approx(c0[1], 1.0, 1e-5) && approx(c0[2], 0.0, 1e-5), "col0={c0:?}");
}

#[test]
fn f_a11_object_dimensions_uses_columns() {
    let mut e = factory();
    let cube = e.find(Kind::Object, "Cube").unwrap();
    e.set_json(cube, "rotation_euler", json!([0.0, 0.0, FRAC_PI_4])).unwrap();
    e.set_json(cube, "scale", json!([2.0, 1.0, 1.0])).unwrap();
    let dims = e.object_dimensions(cube, false).unwrap();
    assert!(approx(dims[0], 4.0, 1e-4) && approx(dims[1], 2.0, 1e-4) && approx(dims[2], 2.0, 1e-4), "dims={dims:?}");
}

#[test]
fn f_a12_matrix_world_setter_factors_deltas() {
    let mut e = NativeEngine::new().unwrap();
    let ob = e.create_object("Delta", None).unwrap();
    e.set_json(ob, "delta_location", json!([10.0, 0.0, 0.0])).unwrap();
    e.set_json(ob, "delta_rotation_euler", json!([0.0, 0.0, FRAC_PI_2])).unwrap();
    e.set_json(ob, "delta_scale", json!([2.0, 4.0, 1.0])).unwrap();
    // Column-major LocRotScale((3, 4, 5), 0, (6, 8, 2))
    let m = json!([
        6.0, 0.0, 0.0, 0.0,
        0.0, 8.0, 0.0, 0.0,
        0.0, 0.0, 2.0, 0.0,
        3.0, 4.0, 5.0, 1.0,
    ]);
    e.set_json(ob, "matrix_world", m).unwrap();
    let loc = e.value(ob).unwrap().floats::<3>("loc");
    let rot = e.value(ob).unwrap().floats::<3>("rot");
    let scale_v = e.get_json(ob, "scale").unwrap();
    let scale = [
        scale_v[0].as_f64().unwrap() as f32,
        scale_v[1].as_f64().unwrap() as f32,
        scale_v[2].as_f64().unwrap() as f32,
    ];
    assert!(approx(loc[0], -7.0, 1e-4) && approx(loc[1], 4.0, 1e-4) && approx(loc[2], 5.0, 1e-4), "loc={loc:?}");
    assert!(approx(rot[2], -FRAC_PI_2, 1e-4), "rot={rot:?}");
    assert!(approx(scale[0], 3.0, 1e-4) && approx(scale[1], 2.0, 1e-4) && approx(scale[2], 2.0, 1e-4), "scale={scale:?}");
    // delta_rotation_quaternion, matrix_local, matrix_basis mapped
    assert!(e.get_json(ob, "delta_rotation_quaternion").is_ok());
    assert!(e.get_json(ob, "matrix_local").is_ok());
    assert!(e.get_json(ob, "matrix_basis").is_ok());
}

#[test]
fn f_a13_set_parent_resets_parentinv() {
    let mut e = NativeEngine::new().unwrap();
    let p1 = e.create_object("P1", None).unwrap();
    let ch = e.create_object("Ch", None).unwrap();
    let trans = json!([
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        1.0, 2.0, 3.0, 1.0,
    ]);
    let ident = [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ];
    e.set_json(ch, "matrix_parent_inverse", trans.clone()).unwrap();
    e.set_json(ch, "parent_type", json!("BONE")).unwrap();
    e.set_json(ch, "parent_bone", json!("Tip")).unwrap();
    assert_eq!(e.value(ch).unwrap().int("partype") & 15, 7);
    assert_eq!(e.value(ch).unwrap().string("parsubstr"), "Tip");
    e.set_ptr(ch, "parent", Some(p1)).unwrap();
    assert_eq!(e.value(ch).unwrap().floats::<16>("parentinv"), ident);
    assert_eq!(e.value(ch).unwrap().int("partype") & 15, 0);
    assert!(e.value(ch).unwrap().string("parsubstr").is_empty());
    e.set_json(ch, "matrix_parent_inverse", trans).unwrap();
    e.set_json(ch, "parent_type", json!("BONE")).unwrap();
    e.set_json(ch, "parent_bone", json!("Tip")).unwrap();
    assert_eq!(e.value(ch).unwrap().int("partype") & 15, 7);
    assert_eq!(e.value(ch).unwrap().string("parsubstr"), "Tip");
    e.set_ptr(ch, "parent", None).unwrap();
    assert_eq!(e.value(ch).unwrap().floats::<16>("parentinv"), ident);
    assert_eq!(e.value(ch).unwrap().int("partype") & 15, 0);
    assert!(e.value(ch).unwrap().string("parsubstr").is_empty());
}

#[test]
fn f_a14_copy_id_clears_fake_user() {
    let mut e = NativeEngine::new().unwrap();
    let m = e.create(Kind::Material, "MatFU").unwrap();
    e.set_json(m, "use_fake_user", json!(true)).unwrap();
    let m2 = e.copy_id(m).unwrap();
    assert_eq!(e.get_json(m2, "use_fake_user").unwrap(), json!(false));
    assert_eq!(e.get_json(m2, "users").unwrap(), json!(0));
}

#[test]
fn f_a15_orphans_purge_removes_non_refcounted_parent() {
    let mut e = NativeEngine::new().unwrap();
    let child = e.create_object("LiveChild", None).unwrap();
    let parent = e.create_unlinked_object("OrphanParent", None).unwrap();
    e.set_ptr(child, "parent", Some(parent)).unwrap();
    assert_eq!(e.get_json(parent, "users").unwrap(), json!(0));
    e.orphans_purge(true, false, true).unwrap();
    assert!(e.find(Kind::Object, "OrphanParent").is_err());
    assert_eq!(e.value(child).unwrap().ptr("parent"), 0);
}

#[test]
fn f_a16_scene_fake_user_count_is_one() {
    let mut e = NativeEngine::new().unwrap();
    let s2 = e.create(Kind::Scene, "S2").unwrap();
    e.set_json(s2, "use_fake_user", json!(true)).unwrap();
    assert_eq!(e.get_json(s2, "users").unwrap(), json!(1));
}

#[test]
fn f_a17_material_remove_checks_curves_and_volume_slots() {
    let mut e = NativeEngine::new().unwrap();
    let cv = e.create(Kind::Curves, "CV").unwrap();
    let mat = e.create(Kind::Material, "MatCV").unwrap();
    e.append_material(cv, mat).unwrap();
    assert!(e.remove(mat).is_err(), "remove() must refuse material used by Curves");
    e.remove_unlinking(mat).unwrap();
    let ptrs: Vec<u64> = e.value(cv).unwrap().pointers("mat").collect();
    assert_eq!(ptrs, vec![0]);
}

#[test]
fn f_a18_linked_object_unselected() {
    let mut e = NativeEngine::new().unwrap();
    let sc = e.active_scene().unwrap();
    let master = e.ptr(sc, "master_collection").unwrap().unwrap();
    let ob = e.create_unlinked_object("X", None).unwrap();
    e.link_object(master, ob).unwrap();
    let sv = e.value(sc).unwrap();
    let vl = sv.list("view_layers").next().unwrap();
    let base = vl.list("object_bases").find(|b| b.ptr("object") == ob.old()).unwrap();
    assert_eq!(base.int("flag") & 1, 0, "newly linked object must not be selected");
}

#[test]
fn f_a19_id_naming_rules() {
    let mut e = NativeEngine::new().unwrap();
    let long = e.create_unlinked_object(&"a".repeat(300), None).unwrap();
    assert_eq!(e.value(long).unwrap().id_name().len(), 255);
    let utf = e.create_unlinked_object(&"\u{00e9}".repeat(200), None).unwrap();
    assert_eq!(e.value(utf).unwrap().id_name().len(), 254);
    let empty = e.create_unlinked_object("", None).unwrap();
    assert_eq!(e.value(empty).unwrap().id_name(), "Object");
    let keep = e.create_unlinked_object("KeepMe", None).unwrap();
    e.set_json(keep, "name", json!("")).unwrap();
    assert_eq!(e.value(keep).unwrap().id_name(), "Object.001");
    let _d0 = e.create_unlinked_object("Dup", None).unwrap();
    let d1 = e.create_unlinked_object("Dup", None).unwrap();
    assert_eq!(e.value(d1).unwrap().id_name(), "Dup.001");
    e.set_json(d1, "name", json!("Dup")).unwrap();
    assert_eq!(e.value(d1).unwrap().id_name(), "Dup.001");
}

#[test]
fn f_a21_create_object_syncs_material_slots() {
    let mut e = NativeEngine::new().unwrap();
    let me = e.create(Kind::Mesh, "MeM").unwrap();
    let mat = e.create(Kind::Material, "M1").unwrap();
    e.append_material(me, mat).unwrap();
    let ob = e.create_object("ObM", Some(me)).unwrap();
    assert_eq!(e.value(ob).unwrap().int("totcol"), 1);
}

#[test]
fn f_a23_remove_active_scene_and_curves_pointcloud_cachefile() {
    let mut e = NativeEngine::new().unwrap();
    let s1 = e.active_scene().unwrap();
    let s2 = e.create(Kind::Scene, "Second").unwrap();
    e.remove_unlinking(s1).unwrap();
    assert_eq!(e.active_scene().unwrap().old(), s2.old());

    let cv = e.create(Kind::Curves, "C").unwrap();
    e.remove(cv).unwrap();
    let pc = e.create(Kind::PointCloud, "P").unwrap();
    e.remove(pc).unwrap();
    let cf = e.create(Kind::CacheFile, "CF").unwrap();
    e.remove(cf).unwrap();
}

#[test]
fn f_a27_object_ray_cast_euclidean_distance() {
    let e = factory();
    let cube = e.find(Kind::Object, "Cube").unwrap();
    let (hit2, _, _, _) = e.object_ray_cast(cube, [0.0, 0.0, 5.0], [0.0, 0.0, -10.0], 2.0, false).unwrap();
    assert!(!hit2, "distance=2.0 must not hit cube at z=1 from z=5");
    let (hit5, _, _, _) = e.object_ray_cast(cube, [0.0, 0.0, 5.0], [0.0, 0.0, -10.0], 5.0, false).unwrap();
    assert!(hit5);
}

#[test]
fn f_b09_b20_direct_dom_node_defaults_and_fresnel_type() {
    let mut e = NativeEngine::new().unwrap();
    let m = e.create(Kind::Material, "M").unwrap();
    let tree = e.ensure_node_tree(m, "Shader Nodetree").unwrap();
    let disp = e.create_node(tree, "ShaderNodeDisplacement", "D").unwrap();
    assert_eq!(e.value(disp).unwrap().int("custom1"), 1);
    let sheen = e.create_node(tree, "ShaderNodeBsdfSheen", "S").unwrap();
    assert_eq!(e.value(sheen).unwrap().int("custom1"), 1);
    let metal = e.create_node(tree, "ShaderNodeBsdfMetallic", "Mt").unwrap();
    assert_eq!(e.value(metal).unwrap().int("custom1"), 4);
    assert_eq!(e.value(metal).unwrap().int("custom2"), 1);
    let ao = e.create_node(tree, "ShaderNodeAmbientOcclusion", "AO").unwrap();
    assert_eq!(e.value(ao).unwrap().int("custom1"), 16);
    let bev = e.create_node(tree, "ShaderNodeBevel", "Bv").unwrap();
    assert_eq!(e.value(bev).unwrap().int("custom1"), 4);
    let wn = e.create_node(tree, "ShaderNodeTexWhiteNoise", "WN").unwrap();
    assert_eq!(e.value(wn).unwrap().int("custom1"), 3);
    let sss = e.create_node(tree, "ShaderNodeSubsurfaceScattering", "SSS").unwrap();
    assert_eq!(e.value(sss).unwrap().int("custom1"), 6);
    let fr = e.create_node(tree, "ShaderNodeFresnel", "Fr").unwrap();
    let rf = e.create_node(tree, "ShaderNodeBsdfRefraction", "Rf").unwrap();
    assert_eq!(e.value(fr).unwrap().int("type"), 127);
    assert_eq!(e.value(rf).unwrap().int("type"), 173);
}

#[test]
fn f_b18_light_props_and_cycles_preview_denoiser() {
    let mut e = NativeEngine::new().unwrap();
    let sc = e.active_scene().unwrap();
    assert_eq!(e.get_json(sc, "cycles.preview_denoiser").unwrap(), json!("AUTO"));
    let l = e.create(Kind::Light, "L").unwrap();
    e.set_json(l, "shape", json!("DISK")).unwrap();
    assert_eq!(e.get_json(l, "shape").unwrap(), json!("DISK"));
    assert_eq!(e.get_json(l, "normalize").unwrap(), json!(true));
    e.set_json(l, "normalize", json!(false)).unwrap();
    assert_eq!(e.get_json(l, "normalize").unwrap(), json!(false));
    assert_eq!(e.get_json(l, "use_soft_falloff").unwrap(), json!(true));
    assert_eq!(e.get_json(l, "diffuse_factor").unwrap(), json!(1.0));
    assert_eq!(e.get_json(l, "specular_factor").unwrap(), json!(1.0));
    assert_eq!(e.get_json(l, "transmission_factor").unwrap(), json!(1.0));
    assert_eq!(e.get_json(l, "volume_factor").unwrap(), json!(1.0));
}
#[test]
fn f_a26_zero_quaternion_matches_blender_180_x() {
    let mut e = NativeEngine::new().unwrap();
    let ob = e.create_object("OQ", None).unwrap();
    e.set_json(ob, "rotation_mode", json!("QUATERNION")).unwrap();
    e.set_json(ob, "rotation_quaternion", json!([0.0, 0.0, 0.0, 0.0])).unwrap();
    let mw = e.document().object_world(ob.old()).unwrap();
    assert!(approx(mw[0][0], 1.0, 1e-5), "mw={mw:?}");
    assert!(approx(mw[1][1], -1.0, 1e-5), "mw={mw:?}");
    assert!(approx(mw[2][2], -1.0, 1e-5), "mw={mw:?}");
}

#[test]
fn f_a03_copy_id_preserves_raw_sdna0_data_matching_owned_address() {
    let mut fe = factory();
    let cube = fe.find(Kind::Object, "Cube").unwrap();
    let me = fe.ptr(cube, "data").unwrap().unwrap();
    let me_old = me.old();
    let target_addr = {
        let blocks = fe.document().blocks();
        let mpos = blocks.iter().position(|b| b.old == me_old).unwrap();
        blocks[mpos + 1].old as i32
    };
    let vals = [target_addr, 0, 1, 2, 3, 4, 5, 6];
    fe.mesh_attribute_set(
        me,
        "addr_probe",
        ba_core::dom::MeshAttributeDomain::Point,
        ba_core::dom::MeshAttributeType::Int,
        ba_core::dom::MeshAttributeValues::Ints(&vals),
    )
    .unwrap();
    let me2 = fe.copy_id(me).unwrap();
    let got = fe
        .foreach_get_ints(me2, "attributes", "addr_probe", 1)
        .unwrap();
    assert_eq!(got, vals);
}
#[test]
fn f_b12_float_exr_hdr_image_colorspace_and_alpha() {
    let mut e = NativeEngine::new().unwrap();
    let exr = e.create_packed_image("t.exr", "t.exr", &[0x76, 0x2f, 0x31, 1, 0, 0, 0, 0]).unwrap();
    assert_eq!(e.value(exr).unwrap().string("colorspace_settings.name"), "Linear Rec.709");
    assert_eq!(e.value(exr).unwrap().int("alpha_mode"), 1);

    let hdr = e.create_packed_image("t.hdr", "t.hdr", b"#?RGBE\nFORMAT=32-bit_rle_rgbe\n\n").unwrap();
    assert_eq!(e.value(hdr).unwrap().string("colorspace_settings.name"), "Linear Rec.709");
    assert_eq!(e.value(hdr).unwrap().int("alpha_mode"), 1);

    let gen_f = e.create(Kind::Image, "F32").unwrap();
    e.set_image_generated_meta(gen_f, 4, 4, [0.0, 0.0, 0.0, 1.0], true, true).unwrap();
    assert_eq!(e.value(gen_f).unwrap().string("colorspace_settings.name"), "Linear Rec.709");
    assert_eq!(e.value(gen_f).unwrap().int("alpha_mode"), 0);

    let ext = e.create(Kind::Image, "Ext").unwrap();
    e.set_image_external_meta(ext, "//env.hdr", 16, 8).unwrap();
    assert_eq!(e.value(ext).unwrap().string("colorspace_settings.name"), "Linear Rec.709");
    assert_eq!(e.value(ext).unwrap().int("alpha_mode"), 1);
}

#[test]
fn f_b15_principled_emission_color_default_is_white() {
    let g = ba_scene_graph::shader::MaterialGraph::principled([0.8; 3]);
    let node = g.nodes.get(&1).unwrap();
    assert_eq!(
        node.params.get("emission_color"),
        Some(&ba_scene_graph::shader::Value::F3([1.0; 3]))
    );
    let ws = ba_blend::writer::Shader::default();
    assert_eq!(ws.emission_color, [1.0; 3]);
}

#[test]
fn f_b22_bmesh_merge_by_distance_and_bevel_defaults() {
    let mut e = factory();
    let cube = e.find(Kind::Object, "Cube").unwrap();
    let me = e.ptr(cube, "data").unwrap().unwrap();
    // Two triangles with two vertices 0.0005 apart (> 0.0001 Blender default, < 0.001 old default).
    let geo = ba_core::dom::mesh::MeshGeometry {
        positions: vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0005, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
        ],
        edges: vec![],
        face_offsets: vec![0, 3, 6],
        corner_verts: vec![0, 1, 2, 3, 4, 5],
        uvs: vec![],
        material_indices: vec![],
        sharp_face: vec![],
        sharp_edge: vec![],
    };
    e.mesh_replace_dropping_attrs(me, &geo).unwrap();
    let after = e.bmesh_apply(cube, &[json!({"op": "merge_by_distance"})]).unwrap();
    // (0,1,0) duplicates weld (6 -> 5), while (0,0,0) and (0.0005,0,0) stay separate.
    assert_eq!(after.positions.len(), 5);
}

#[test]
fn f_c07_c21_keyframe_defaults_and_cont_accel_handles() {
    let mut e = factory();
    let cube = e.find(Kind::Object, "Cube").unwrap();
    e.set_json(cube, "location", json!([2.0, 0.0, 0.0])).unwrap();
    e.keyframe_insert(cube, "location", 0, Some(5.0)).unwrap();
    {
        let act = e.document().actions().next().unwrap();
        let fc = act.all_fcurves().next().unwrap();
        let k0 = &fc.keyframes[0];
        assert_eq!(k0.handle_left, [4.0, 2.0]);
        assert_eq!(k0.handle_right, [6.0, 2.0]);
        assert!(approx(k0.back, 1.70158, 1e-4), "back={}", k0.back);
        assert!(approx(k0.amplitude, 0.8, 1e-4), "amp={}", k0.amplitude);
        assert!(approx(k0.period, 4.1, 1e-4), "period={}", k0.period);
    }

    // (0, 0), (10, 2), (20, 10) with AUTO_CLAMPED -> hl=[6.6667, 0.0], hr=[13.3333, 4.0]
    let mut e2 = factory();
    let c2 = e2.find(Kind::Object, "Cube").unwrap();
    for (f, v) in [(0.0, 0.0), (10.0, 2.0), (20.0, 10.0)] {
        e2.set_json(c2, "location", json!([v, 0.0, 0.0])).unwrap();
        e2.keyframe_insert(c2, "location", 0, Some(f)).unwrap();
    }
    let act = e2.document().actions().next().unwrap();
    let fc = act.all_fcurves().next().unwrap();
    let k1 = &fc.keyframes[1];
    assert!(approx(k1.handle_left[0], 20.0 / 3.0, 1e-4), "hl={:?}", k1.handle_left);
    assert!(approx(k1.handle_left[1], 0.0, 1e-4), "hl={:?}", k1.handle_left);
    assert!(approx(k1.handle_right[0], 40.0 / 3.0, 1e-4), "hr={:?}", k1.handle_right);
    assert!(approx(k1.handle_right[1], 4.0, 1e-4), "hr={:?}", k1.handle_right);
}

#[test]
fn f_c22_bind_action_updates_slot_name() {
    let mut e = NativeEngine::new().unwrap();
    let a = e.create_object("A", None).unwrap();
    let b = e.create_object("B", None).unwrap();
    e.keyframe_insert(a, "location", 0, Some(1.0)).unwrap();
    e.keyframe_insert(b, "location", 0, Some(1.0)).unwrap();
    let (act_a, slot_a) = e.bound_action(a).unwrap().unwrap();
    e.bind_action(b, Some((act_a, slot_a))).unwrap();
    let adt_b = e.value(b).unwrap().follow("adt").unwrap();
    assert_eq!(adt_b.string("slot_name"), "OBA");
}

#[test]
fn f_b01_new_camera_with_dof_enabled_evaluates_cleanly() {
    let mut e = factory();
    let sc = e.active_scene().unwrap();
    let cam = e.create(Kind::Camera, "DofCam").unwrap();
    e.set_json(cam, "dof.use_dof", json!(true)).unwrap();
    let cam_ob = e.create_object("DofCamOb", Some(cam)).unwrap();
    e.set_ptr(sc, "camera", Some(cam_ob)).unwrap();
    // Snapshot evaluation must succeed without "invalid depth of field".
    let _snap = e.snapshot();
    if let Ok(out) = std::env::var("BAKU_STAGE2_DUMP_BLEND") {
        let l = e.create(Kind::Light, "NewLight").unwrap();
        let _ = e.create_object("NewLightOb", Some(l)).unwrap();
        let m = e.create(Kind::Material, "NewMat").unwrap();
        e.set_json(m, "use_fake_user", json!(true)).unwrap();
        let tree = e.ensure_node_tree(m, "Shader Nodetree").unwrap();
        let rc = e.create_node(tree, "ShaderNodeRGBCurve", "RC").unwrap();
        e.init_curve_mapping(rc, 4, 0.0, 1.0).unwrap();
        let w = e.create(Kind::World, "NewWorld").unwrap();
        e.set_json(w, "use_fake_user", json!(true)).unwrap();
        let col = e.create(Kind::Collection, "Props").unwrap();
        e.set_json(col, "use_fake_user", json!(true)).unwrap();
        let _sc2 = e.create(Kind::Scene, "NewScene").unwrap();
        let arm = e.create(Kind::Armature, "NewArm").unwrap();
        e.create_bone(arm, "B0", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], None).unwrap();
        let ao = e.create_object("NewArmOb", Some(arm)).unwrap();
        e.ensure_object_pose(ao).unwrap();
        let co = e.create_object("ConOb", None).unwrap();
        let lim = e.create_constraint(co, "LIMIT_LOCATION", "MutedLim").unwrap();
        e.set_json(lim, "mute", json!(true)).unwrap();
        for ct in ["TRACK_TO", "FOLLOW_PATH", "LOCKED_TRACK", "STRETCH_TO", "FLOOR", "MAINTAIN_VOLUME", "SHRINKWRAP", "ACTION", "CHILD_OF"] {
            e.create_constraint(co, ct, ct).unwrap();
        }
        let cube = e.find(Kind::Object, "Cube").unwrap();
        e.shape_key_add(cube, "Key", false).unwrap();
        e.shape_key_add(cube, "Key", false).unwrap();
        e.save(out).unwrap();
    }
}