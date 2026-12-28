//! Package B armature C ABI: bone listing, evaluated bone matrices, bone parenting,
//! armature creation/replacement, batch keying, NLA layers, IK constraints,
//! engine-backed IK and .blend save/reopen roundtrip.

use ba_core::dom::mesh::MeshGeometry;
use ba_core::dom::{Kind, NativeEngine};
use ba_ffi::*;
use std::ffi::CString;

fn ok(status: BaStatus, what: &str) {
    assert_eq!(
        status,
        BaStatus::Ok,
        "{what}: {}",
        ba_ffi::last_error_string()
    );
}

fn cstr(s: &str) -> CString {
    CString::new(s).unwrap()
}

fn approx(a: f32, b: f32) -> bool {
    (a - b).abs() <= 1e-3 * b.abs().max(1.0)
}

fn approx_vec3(actual: [f32; 3], expected: [f32; 3], tolerance: f32) -> bool {
    (0..3).all(|i| (actual[i] - expected[i]).abs() <= tolerance)
}

fn object_id(scene: u64, name: &str) -> u32 {
    let name = cstr(name);
    let mut id = 0u32;
    ok(
        unsafe { ba_scene_find_object(scene, name.as_ptr(), &mut id) },
        "scene_find_object",
    );
    id
}

fn cube_geometry() -> MeshGeometry {
    let positions = vec![
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ];
    let faces = [
        [0, 2, 3, 1],
        [4, 5, 7, 6],
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 4, 6, 2],
        [1, 3, 7, 5],
    ];
    let corner_verts = faces.iter().flatten().copied().collect();
    let face_offsets = (0..=faces.len() as i32).map(|i| i * 4).collect();
    MeshGeometry {
        positions,
        edges: Vec::new(),
        face_offsets,
        corner_verts,
        uvs: Vec::new(),
        material_indices: Vec::new(),
        sharp_face: Vec::new(),
        sharp_edge: Vec::new(),
    }
}

fn cube_mesh_object(engine: &mut NativeEngine, name: &str) -> ba_core::dom::Handle {
    let mesh = engine.create(Kind::Mesh, &format!("{name}Mesh")).unwrap();
    engine.mesh_replace(mesh, &cube_geometry()).unwrap();
    engine.create_object(name, Some(mesh)).unwrap()
}

type BoneDesc<'a> = (&'a str, i32, [f32; 3], [f32; 3], f32);

fn build_bones(bones: &[BoneDesc<'_>]) -> (Vec<BaBoneDef>, Vec<u8>) {
    let mut names = Vec::new();
    let mut defs = Vec::new();
    for (name, parent, head, tail, roll) in bones {
        let offset = names.len() as u32;
        names.extend_from_slice(name.as_bytes());
        names.push(0);
        defs.push(BaBoneDef {
            name_off: offset,
            name_len: name.len() as u32,
            parent: *parent,
            head: *head,
            tail: *tail,
            roll: *roll,
        });
    }
    (defs, names)
}

fn put_armature(scene: u64, object: u32, bones: &[BoneDesc<'_>]) -> BaStatus {
    let (defs, names) = build_bones(bones);
    unsafe {
        ba_armature_put(
            scene,
            object,
            defs.as_ptr(),
            defs.len(),
            names.as_ptr(),
            names.len(),
        )
    }
}

fn chain_bones() -> [BoneDesc<'static>; 3] {
    [
        ("Root", -1, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], 0.0),
        ("Mid", 0, [0.0, 1.0, 0.0], [0.0, 2.0, 0.0], 0.0),
        ("Tip", 1, [0.0, 2.0, 0.0], [0.0, 3.0, 0.0], 0.0),
    ]
}

fn bone_names(scene: u64, object: u32) -> Vec<String> {
    let mut needed = 0usize;
    assert_eq!(
        unsafe { ba_armature_bones(scene, object, std::ptr::null_mut(), 0, &mut needed) },
        BaStatus::BufferTooSmall,
        "length query: {}",
        ba_ffi::last_error_string()
    );
    let mut buffer = vec![0u8; needed];
    let mut length = 0usize;
    ok(
        unsafe {
            ba_armature_bones(
                scene,
                object,
                buffer.as_mut_ptr(),
                buffer.len(),
                &mut length,
            )
        },
        "bones",
    );
    assert_eq!(length, needed);
    buffer[..length]
        .split(|&byte| byte == 0)
        .filter(|item| !item.is_empty())
        .map(|item| String::from_utf8(item.to_vec()).unwrap())
        .collect()
}

fn bone_matrix(scene: u64, object: u32, bone: &str, frame: f32) -> [f32; 12] {
    let bone = cstr(bone);
    let mut out = [0.0f32; 12];
    ok(
        unsafe { ba_armature_bone_matrix(scene, object, bone.as_ptr(), frame, out.as_mut_ptr()) },
        "bone_matrix",
    );
    out
}

fn bone_tail(matrix: &[f32; 12], length: f32) -> [f32; 3] {
    [
        matrix[3] + matrix[1] * length,
        matrix[7] + matrix[5] * length,
        matrix[11] + matrix[9] * length,
    ]
}

fn bone_dir(matrix: &[f32; 12]) -> [f32; 3] {
    [matrix[1], matrix[5], matrix[9]]
}

#[allow(clippy::too_many_arguments)]
fn key_bones(
    scene: u64,
    object: u32,
    layer: &str,
    mode: u32,
    frames: &[f32],
    bones: &[&str],
    quats: &[f32],
    locations: Option<&[f32]>,
) -> BaStatus {
    let layer = cstr(layer);
    let mut names = Vec::new();
    for bone in bones {
        names.extend_from_slice(bone.as_bytes());
        names.push(0);
    }
    unsafe {
        ba_armature_key_bones(
            scene,
            object,
            layer.as_ptr(),
            mode,
            frames.as_ptr(),
            frames.len(),
            names.as_ptr(),
            names.len(),
            bones.len(),
            quats.as_ptr(),
            locations.map_or(std::ptr::null(), |values| values.as_ptr()),
        )
    }
}

fn quat_z(degrees: f32) -> [f32; 4] {
    let half = degrees.to_radians() * 0.5;
    [0.0, 0.0, half.sin(), half.cos()]
}

fn object_center(scene: u64, object: u32) -> [f32; 3] {
    let mut bounds = BaBounds::default();
    ok(
        unsafe { ba_object_bounds(scene, object, 1, &mut bounds) },
        "object_bounds",
    );
    let mut center = [0.0; 3];
    for axis in 0..3 {
        center[axis] = 0.5 * (bounds.min[axis] + bounds.max[axis]);
    }
    center
}

#[test]
fn bone_def_layout_is_flat_and_forty_bytes() {
    assert_eq!(std::mem::size_of::<BaBoneDef>(), 40);
    let def = BaBoneDef {
        name_off: 0,
        name_len: 4,
        parent: -1,
        head: [1.0, 2.0, 3.0],
        tail: [4.0, 5.0, 6.0],
        roll: 0.5,
    };
    assert_eq!(def.parent, -1);
}

#[test]
fn bones_and_matrices_follow_frame_and_subframe_and_report_names() {
    let mut engine = NativeEngine::new().unwrap();
    engine.create_object("Rig", None).unwrap();
    engine.flush_deferred().unwrap();
    with_engine_scene(&mut engine, |scene| {
        let rig = object_id(scene, "Rig");
        ok(put_armature(scene, rig, &chain_bones()), "armature_put");
        assert_eq!(bone_names(scene, rig), ["Root", "Mid", "Tip"]);

        let frames = [12.0f32, 13.0];
        let mut quats = Vec::new();
        quats.extend_from_slice(&[0.0, 0.0, 0.0, 1.0]);
        quats.extend_from_slice(&quat_z(90.0));
        ok(
            key_bones(scene, rig, "", 0, &frames, &["Root"], &quats, None),
            "key own action",
        );

        let rest = bone_matrix(scene, rig, "Tip", 12.0);
        assert!(approx_vec3(bone_tail(&rest, 1.0), [0.0, 3.0, 0.0], 1e-3));
        let half = bone_matrix(scene, rig, "Tip", 12.5);
        let dir = bone_dir(&half);
        assert!(
            approx(dir[0], -std::f32::consts::FRAC_1_SQRT_2),
            "x {dir:?}"
        );
        assert!(approx(dir[1], std::f32::consts::FRAC_1_SQRT_2), "y {dir:?}");
        let end = bone_matrix(scene, rig, "Tip", 13.0);
        assert!(approx_vec3(bone_tail(&end, 1.0), [-3.0, 0.0, 0.0], 1e-3));

        // Moving the armature object multiplies the world-space bone matrix.
        ok(ba_scene_pose(scene, rig, 0, 0, 1.0, 2.0, 3.0), "move rig");
        let moved = bone_matrix(scene, rig, "Tip", 12.0);
        assert!(approx_vec3(
            [moved[3], moved[7], moved[11]],
            [1.0, 4.0, 3.0],
            1e-3
        ));

        let wrong = cstr("MissingBone");
        let mut out = [0.0f32; 12];
        let status =
            unsafe { ba_armature_bone_matrix(scene, rig, wrong.as_ptr(), 12.0, out.as_mut_ptr()) };
        assert_eq!(status, BaStatus::InvalidArgument);
        let message = ba_ffi::last_error_string();
        assert!(message.contains("Root") && message.contains("Mid") && message.contains("Tip"));
    });
}

#[test]
fn parent_bone_cube_follows_bone_tail_and_validates_hierarchy() {
    let mut engine = NativeEngine::new().unwrap();
    engine.create_object("Rig", None).unwrap();
    cube_mesh_object(&mut engine, "Cup");
    engine.flush_deferred().unwrap();
    with_engine_scene(&mut engine, |scene| {
        let rig = object_id(scene, "Rig");
        let cup = object_id(scene, "Cup");
        ok(put_armature(scene, rig, &chain_bones()), "armature_put");
        ok(ba_scene_pose(scene, cup, 0, 0, 0.0, 0.0, 0.0), "cup origin");
        let bone = cstr("Tip");
        ok(
            unsafe { ba_object_parent_bone(scene, cup, rig, bone.as_ptr()) },
            "parent_bone",
        );
        let frames = [12.0f32, 14.0];
        let mut quats = Vec::new();
        quats.extend_from_slice(&[0.0, 0.0, 0.0, 1.0]);
        quats.extend_from_slice(&quat_z(90.0));
        ok(
            key_bones(scene, rig, "", 0, &frames, &["Root"], &quats, None),
            "key root",
        );
        ok(ba_scene_frame(scene, 12), "frame 12");
        let matrix = bone_matrix(scene, rig, "Tip", 12.0);
        let expected = [matrix[3], matrix[7], matrix[11]];
        assert!(approx_vec3(object_center(scene, cup), expected, 2e-3));

        ok(ba_scene_frame(scene, 13), "frame 13");
        let matrix13 = bone_matrix(scene, rig, "Tip", 13.0);
        let expected13 = [matrix13[3], matrix13[7], matrix13[11]];
        assert!(approx_vec3(object_center(scene, cup), expected13, 2e-3));

        let matrix_frac = bone_matrix(scene, rig, "Tip", 13.5);
        assert!(!approx_vec3(
            bone_tail(&matrix13, 1.0),
            bone_tail(&matrix_frac, 1.0),
            1e-3
        ));

        let wrong = cstr("Nope");
        let status = unsafe { ba_object_parent_bone(scene, cup, rig, wrong.as_ptr()) };
        assert_eq!(status, BaStatus::InvalidArgument);
        assert!(ba_ffi::last_error_string().contains("Root"));

        let root = cstr("Root");
        assert_eq!(
            unsafe { ba_object_parent_bone(scene, rig, rig, root.as_ptr()) },
            BaStatus::InvalidArgument
        );
        assert_eq!(
            unsafe { ba_object_parent_bone(scene, cup, cup, root.as_ptr()) },
            BaStatus::InvalidArgument
        );
    });
}

#[test]
fn parent_bone_cycle_between_two_armatures_is_refused() {
    let mut engine = NativeEngine::new().unwrap();
    engine.create_object("RigA", None).unwrap();
    engine.create_object("RigB", None).unwrap();
    engine.flush_deferred().unwrap();
    with_engine_scene(&mut engine, |scene| {
        let a = object_id(scene, "RigA");
        let b = object_id(scene, "RigB");
        ok(put_armature(scene, a, &chain_bones()), "put A");
        ok(put_armature(scene, b, &chain_bones()), "put B");
        let root = cstr("Root");
        ok(
            unsafe { ba_object_parent_bone(scene, b, a, root.as_ptr()) },
            "B on A",
        );
        assert_eq!(
            unsafe { ba_object_parent_bone(scene, a, b, root.as_ptr()) },
            BaStatus::InvalidArgument
        );
        assert!(ba_ffi::last_error_string().contains("cycle"));
    });
}

#[test]
fn key_bones_layers_replace_combine_and_save_reopen() {
    let mut engine = NativeEngine::new().unwrap();
    engine.create_object("Rig", None).unwrap();
    engine.flush_deferred().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("layers.blend");
    let c_path = cstr(path.to_str().unwrap());

    with_engine_scene(&mut engine, |scene| {
        let rig = object_id(scene, "Rig");
        ok(put_armature(scene, rig, &chain_bones()), "put");
        // Own action keys Mid (rotation plus location), not Root.
        let frames = [0.0f32, 60.0];
        let q = quat_z(10.0);
        let quats = [q[0], q[1], q[2], q[3], q[0], q[1], q[2], q[3]];
        let locations = [0.0f32, 0.0, 0.5, 0.0, 0.0, 0.5];
        ok(
            key_bones(
                scene,
                rig,
                "",
                0,
                &frames,
                &["Mid"],
                &quats,
                Some(locations.as_slice()),
            ),
            "own action",
        );
        let mid30 = bone_matrix(scene, rig, "Mid", 30.0);
        assert!(approx(mid30[11], 0.5), "location key: {}", mid30[11]);
        ok(ba_scene_frame(scene, 30), "frame 30");

        // Replace layer from frame 48 on leaves 47 alone and holds at 60.
        let layer = [48.0f32, 60.0];
        let ninety = [quat_z(90.0), quat_z(90.0)];
        let flat: Vec<f32> = ninety.iter().flatten().copied().collect();
        ok(
            key_bones(scene, rig, "fall", 0, &layer, &["Root"], &flat, None),
            "replace layer",
        );
        let at47 = bone_dir(&bone_matrix(scene, rig, "Root", 47.0));
        assert!(approx_vec3(at47, [0.0, 1.0, 0.0], 1e-3), "47 {at47:?}");
        let at48 = bone_dir(&bone_matrix(scene, rig, "Root", 48.0));
        assert!(approx_vec3(at48, [-1.0, 0.0, 0.0], 1e-3), "48 {at48:?}");
        let at60 = bone_dir(&bone_matrix(scene, rig, "Root", 60.0));
        assert!(approx_vec3(at60, [-1.0, 0.0, 0.0], 1e-3), "60 {at60:?}");

        // Same layer name replaces the strip in place.
        let sixty = [quat_z(60.0), quat_z(60.0)];
        let flat: Vec<f32> = sixty.iter().flatten().copied().collect();
        ok(
            key_bones(scene, rig, "fall", 0, &layer, &["Root"], &flat, None),
            "replace layer again",
        );
        let at48 = bone_dir(&bone_matrix(scene, rig, "Root", 48.0));
        assert!(
            approx_vec3(
                at48,
                [
                    -(60.0f32.to_radians()).sin(),
                    (60.0f32.to_radians()).cos(),
                    0.0
                ],
                1e-3
            ),
            "48 replaced {at48:?}"
        );

        // Combine layers below the own action stack: base Replace 30 + Combine 30 = 60.
        let all = [61.0f32, 90.0];
        let thirty = [quat_z(30.0), quat_z(30.0)];
        let flat: Vec<f32> = thirty.iter().flatten().copied().collect();
        ok(
            key_bones(scene, rig, "base", 0, &all, &["Root"], &flat, None),
            "base layer",
        );
        ok(
            key_bones(scene, rig, "add", 1, &all, &["Root"], &flat, None),
            "combine layer",
        );
        let at70 = bone_dir(&bone_matrix(scene, rig, "Root", 70.0));
        assert!(
            approx_vec3(
                at70,
                [
                    -(60.0f32.to_radians()).sin(),
                    (60.0f32.to_radians()).cos(),
                    0.0
                ],
                2e-3
            ),
            "combine {at70:?}"
        );

        ok(
            unsafe { ba_scene_save_blend(scene, c_path.as_ptr()) },
            "save layers",
        );
    });

    let mut opened = NativeEngine::open(&path).unwrap();
    opened.flush_deferred().unwrap();
    with_engine_scene(&mut opened, |scene| {
        let rig = object_id(scene, "Rig");
        assert_eq!(bone_names(scene, rig), ["Root", "Mid", "Tip"]);
        let at47 = bone_dir(&bone_matrix(scene, rig, "Root", 47.0));
        assert!(approx_vec3(at47, [0.0, 1.0, 0.0], 1e-3));
        let at48 = bone_dir(&bone_matrix(scene, rig, "Root", 48.0));
        assert!(
            approx_vec3(
                at48,
                [
                    -(60.0f32.to_radians()).sin(),
                    (60.0f32.to_radians()).cos(),
                    0.0
                ],
                1e-3
            ),
            "reopen replace {at48:?}"
        );
        let at70 = bone_dir(&bone_matrix(scene, rig, "Root", 70.0));
        assert!(
            approx_vec3(
                at70,
                [
                    -(60.0f32.to_radians()).sin(),
                    (60.0f32.to_radians()).cos(),
                    0.0
                ],
                2e-3
            ),
            "reopen combine {at70:?}"
        );
        let mid30 = bone_matrix(scene, rig, "Mid", 30.0);
        assert!(approx(mid30[11], 0.5), "reopen location {}", mid30[11]);
    });
}

#[test]
fn armature_put_twice_keeps_keys_ik_parent_and_saves() {
    let mut engine = NativeEngine::new().unwrap();
    engine.create_object("Rig", None).unwrap();
    cube_mesh_object(&mut engine, "Cup");
    engine.create_object("Target", None).unwrap();
    engine.flush_deferred().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("package_b.blend");
    let c_path = cstr(path.to_str().unwrap());

    with_engine_scene(&mut engine, |scene| {
        let rig = object_id(scene, "Rig");
        let cup = object_id(scene, "Cup");
        let target = object_id(scene, "Target");
        ok(put_armature(scene, rig, &chain_bones()), "put first");
        let mut kind = 0u32;
        ok(unsafe { ba_object_kind(scene, rig, &mut kind) }, "kind");
        assert_eq!(kind, BA_OBJ_ARMATURE);

        let frames = [12.0f32, 13.0];
        let mut quats = Vec::new();
        quats.extend_from_slice(&[0.0, 0.0, 0.0, 1.0]);
        quats.extend_from_slice(&quat_z(60.0));
        ok(
            key_bones(scene, rig, "", 0, &frames, &["Mid"], &quats, None),
            "key Mid",
        );
        let tip = cstr("Tip");
        ok(
            unsafe { ba_object_parent_bone(scene, cup, rig, tip.as_ptr()) },
            "parent bone",
        );
        ok(
            ba_scene_pose(scene, target, 0, 0, 0.9, 3.2, 0.0),
            "target loc",
        );

        ok(ba_scene_pose(scene, rig, 0, 0, 0.0, 0.0, 0.0), "rig origin");
        let no_sub = std::ptr::null();
        ok(
            unsafe {
                ba_armature_add_ik(
                    scene,
                    rig,
                    tip.as_ptr(),
                    target,
                    no_sub,
                    0,
                    no_sub,
                    0.0,
                    1,
                    100,
                )
            },
            "add ik",
        );

        // Replace the same bones with a longer tip: keys and constraint survive.
        let mut second = chain_bones();
        second[2].3 = [0.0, 3.5, 0.0];
        ok(put_armature(scene, rig, &second), "put second");
        assert_eq!(bone_names(scene, rig), ["Root", "Mid", "Tip"]);
        let at_half = bone_matrix(scene, rig, "Mid", 12.5);
        let dir_vec = bone_dir(&at_half);
        assert!(
            dir_vec[0] < -0.4 && dir_vec[1] > 0.7,
            "keyed rotation survived: {dir_vec:?}"
        );

        let tip_pose = bone_matrix(scene, rig, "Tip", 0.0);
        let tail = bone_tail(&tip_pose, 1.5);
        let dist = ((tail[0] - 0.9).powi(2) + (tail[1] - 3.2).powi(2)).sqrt();
        assert!(dist < 0.05, "IK solved tail {tail:?} dist {dist}");

        ok(ba_scene_frame(scene, 12), "frame 12");
        let tip_pose = bone_matrix(scene, rig, "Tip", 12.0);
        let expected = [tip_pose[3], tip_pose[7], tip_pose[11]];
        assert!(approx_vec3(object_center(scene, cup), expected, 5e-3));

        ok(
            unsafe { ba_scene_save_blend(scene, c_path.as_ptr()) },
            "save package b",
        );
    });

    let mut opened = NativeEngine::open(&path).unwrap();
    opened.flush_deferred().unwrap();
    with_engine_scene(&mut opened, |scene| {
        let rig = object_id(scene, "Rig");
        let cup = object_id(scene, "Cup");
        assert_eq!(bone_names(scene, rig), ["Root", "Mid", "Tip"]);
        let at_half = bone_matrix(scene, rig, "Mid", 12.5);
        let dir_vec = bone_dir(&at_half);
        assert!(
            dir_vec[0] < -0.4 && dir_vec[1] > 0.7,
            "reopen keyed {dir_vec:?}"
        );
        let tip_pose = bone_matrix(scene, rig, "Tip", 0.0);
        let tail = bone_tail(&tip_pose, 1.5);
        let dist = ((tail[0] - 0.9).powi(2) + (tail[1] - 3.2).powi(2)).sqrt();
        assert!(dist < 0.05, "reopen IK tail {tail:?} dist {dist}");
        ok(ba_scene_frame(scene, 12), "reopen frame 12");
        let tip_pose = bone_matrix(scene, rig, "Tip", 12.0);
        let expected = [tip_pose[3], tip_pose[7], tip_pose[11]];
        assert!(approx_vec3(object_center(scene, cup), expected, 5e-3));
    });
}

#[test]
fn add_ik_with_pole_target_solves_chain() {
    let mut engine = NativeEngine::new().unwrap();
    engine.create_object("Rig", None).unwrap();
    engine.create_object("Target", None).unwrap();
    engine.create_object("Pole", None).unwrap();
    engine.flush_deferred().unwrap();
    with_engine_scene(&mut engine, |scene| {
        let rig = object_id(scene, "Rig");
        let target = object_id(scene, "Target");
        let pole = object_id(scene, "Pole");
        ok(put_armature(scene, rig, &chain_bones()), "put");
        ok(ba_scene_pose(scene, target, 0, 0, 0.6, 2.0, 0.0), "target");
        ok(ba_scene_pose(scene, pole, 0, 0, 1.0, 1.0, 0.0), "pole");
        let tip = cstr("Tip");
        let no_sub = std::ptr::null();
        ok(
            unsafe {
                ba_armature_add_ik(
                    scene,
                    rig,
                    tip.as_ptr(),
                    target,
                    no_sub,
                    pole,
                    no_sub,
                    0.0,
                    3,
                    150,
                )
            },
            "add ik pole",
        );
        let tip_pose = bone_matrix(scene, rig, "Tip", 0.0);
        let tail = bone_tail(&tip_pose, 1.0);
        let dist = ((tail[0] - 0.6).powi(2) + (tail[1] - 2.0).powi(2)).sqrt();
        assert!(dist < 0.05, "pole IK tail {tail:?} dist {dist}");
    });
}

#[test]
fn solve_fullbody_ik_engine_two_bone_fabrik_and_single() {
    let mut engine = NativeEngine::new().unwrap();
    engine.create_object("Rig", None).unwrap();
    engine.create_object("Solo", None).unwrap();
    engine.flush_deferred().unwrap();
    with_engine_scene(&mut engine, |scene| {
        let rig = object_id(scene, "Rig");
        ok(put_armature(scene, rig, &chain_bones()), "put rig");
        let solo = object_id(scene, "Solo");
        ok(
            put_armature(
                scene,
                solo,
                &[("Root", -1, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], 0.0)],
            ),
            "put solo",
        );

        let target = [1.2f32, 1.0, 0.0];
        let pole = [0.0f32, 0.0, 1.0];
        let mid = cstr("Mid");
        ok(
            unsafe {
                ba_anim_solve_fullbody_ik(
                    scene,
                    rig,
                    5,
                    mid.as_ptr(),
                    2,
                    target.as_ptr(),
                    pole.as_ptr(),
                    50,
                )
            },
            "solve two-bone",
        );
        let matrix = bone_matrix(scene, rig, "Mid", 5.0);
        let tail = bone_tail(&matrix, 1.0);
        assert!(
            approx_vec3(tail, target, 0.03),
            "two-bone tail {tail:?} target {target:?}"
        );

        let tip = cstr("Tip");
        let target3 = [0.8f32, 1.2, 0.4];
        ok(
            unsafe {
                ba_anim_solve_fullbody_ik(
                    scene,
                    rig,
                    7,
                    tip.as_ptr(),
                    3,
                    target3.as_ptr(),
                    pole.as_ptr(),
                    100,
                )
            },
            "solve FABRIK",
        );
        let matrix = bone_matrix(scene, rig, "Tip", 7.0);
        let tail = bone_tail(&matrix, 1.0);
        assert!(
            approx_vec3(tail, target3, 0.05),
            "FABRIK tail {tail:?} target {target3:?}"
        );

        let root = cstr("Root");
        let target1 = [1.0f32, 0.0, 0.0];
        let no_pole = std::ptr::null();
        ok(
            unsafe {
                ba_anim_solve_fullbody_ik(
                    scene,
                    solo,
                    3,
                    root.as_ptr(),
                    1,
                    target1.as_ptr(),
                    no_pole,
                    10,
                )
            },
            "solve single",
        );
        let matrix = bone_matrix(scene, solo, "Root", 3.0);
        let tail = bone_tail(&matrix, 1.0);
        assert!(
            approx_vec3(tail, target1, 0.03),
            "single tail {tail:?} target {target1:?}"
        );

        assert_eq!(
            unsafe {
                ba_anim_solve_fullbody_ik(
                    scene,
                    rig,
                    5,
                    mid.as_ptr(),
                    0,
                    target.as_ptr(),
                    no_pole,
                    10,
                )
            },
            BaStatus::InvalidArgument
        );
        let wrong = cstr("NoSuchBone");
        assert_eq!(
            unsafe {
                ba_anim_solve_fullbody_ik(
                    scene,
                    rig,
                    5,
                    wrong.as_ptr(),
                    2,
                    target.as_ptr(),
                    no_pole,
                    10,
                )
            },
            BaStatus::InvalidArgument
        );
        let message = ba_ffi::last_error_string();
        assert!(message.contains("Root") && message.contains("Mid") && message.contains("Tip"));
    });
}

#[test]
fn armature_validation_errors_are_rejected() {
    let mut engine = NativeEngine::new().unwrap();
    engine.create_object("Rig", None).unwrap();
    cube_mesh_object(&mut engine, "Box");
    engine.flush_deferred().unwrap();
    with_engine_scene(&mut engine, |scene| {
        let rig = object_id(scene, "Rig");
        let box_obj = object_id(scene, "Box");

        // Duplicate names, out-of-range parents and zero-length bones.
        assert_eq!(
            put_armature(
                scene,
                rig,
                &[
                    ("A", -1, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], 0.0),
                    ("A", -1, [0.0, 1.0, 0.0], [0.0, 2.0, 0.0], 0.0),
                ]
            ),
            BaStatus::InvalidArgument
        );
        assert_eq!(
            put_armature(
                scene,
                rig,
                &[("A", 5, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], 0.0)]
            ),
            BaStatus::InvalidArgument
        );
        assert_eq!(
            put_armature(
                scene,
                rig,
                &[("A", -1, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.0)]
            ),
            BaStatus::InvalidArgument
        );
        // Mesh object cannot hold an armature.
        assert_eq!(
            put_armature(scene, box_obj, &chain_bones()),
            BaStatus::InvalidArgument
        );
        // Mesh object has no bones.
        let mut length = 0usize;
        assert_eq!(
            unsafe { ba_armature_bones(scene, box_obj, std::ptr::null_mut(), 0, &mut length) },
            BaStatus::InvalidArgument
        );

        ok(put_armature(scene, rig, &chain_bones()), "put valid");
        let frames = [1.0f32, 1.0];
        let quats = [0.0f32; 8];
        assert_eq!(
            key_bones(scene, rig, "", 0, &frames, &["Root"], &quats, None),
            BaStatus::InvalidArgument
        );
        let frames = [1.0f32, 2.0];
        assert_eq!(
            key_bones(scene, rig, "", 2, &frames, &["Root"], &quats, None),
            BaStatus::InvalidArgument
        );
        assert_eq!(
            key_bones(scene, rig, "", 0, &frames, &["Missing"], &quats, None),
            BaStatus::InvalidArgument
        );
        assert!(ba_ffi::last_error_string().contains("Root"));
        let tip = cstr("Tip");
        let no_sub = std::ptr::null();
        assert_eq!(
            unsafe {
                ba_armature_add_ik(
                    scene,
                    rig,
                    tip.as_ptr(),
                    box_obj,
                    no_sub,
                    0,
                    no_sub,
                    0.0,
                    300,
                    10,
                )
            },
            BaStatus::InvalidArgument
        );
    });
}
