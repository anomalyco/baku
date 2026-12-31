//! Exercise the public ABI in its standalone graph, including from Tear.
#![allow(unexpected_cfgs)]
#[cfg(not(feature = "standalone-pbt"))]
#[test]
fn standalone_motion_interop() {
    assert!(
        std::process::Command::new(env!("CARGO"))
            .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/.."))
            .args([
                "test",
                "--locked",
                "-p",
                "ba-ffi",
                "--test",
                "pbt_ffi_motion_interop"
            ])
            .status()
            .unwrap()
            .success()
    );
}

#[cfg(feature = "standalone-pbt")]
mod standalone {
    use ba_core::dom::{Kind, NativeEngine};
    use ba_ffi::*;
    use ba_data_abi::scene_graph::{H, Id, NULL, Snapshot, Validated, shader::Value};
    use sha2::{Digest, Sha256};
    use std::{
        collections::BTreeMap,
        env,
        ffi::{CStr, CString},
        fs,
        path::{Path, PathBuf},
        process::Command,
    };
    fn path(p: &Path) -> CString {
        CString::new(p.to_str().unwrap()).unwrap()
    }
    fn error() -> String {
        unsafe { CStr::from_ptr(ba_last_error()) }
            .to_str()
            .unwrap()
            .into()
    }
    fn ok(rc: BaStatus) {
        assert_eq!(rc, BaStatus::Ok, "{}", error());
    }

    // Generate real SDNA with NativeEngine + ba-ffi, then cross the C ABI.
    fn author_glow(root: &Path, png: &Path, t: f32, packed: bool) {
        let mut engine = ba_core::dom::NativeEngine::new().unwrap();
        let ((), _) = ba_ffi::with_engine_scene(&mut engine, |s| unsafe {
            let mut mat_id = 0u32;
            let mut obj_id = 0u32;
            let mut tex_id = 0u32;
            let mat = BaMaterial {
                rgb: [0.8, 0.8, 0.8],
                metallic: 0.0,
                roughness: 0.5,
                emission: [1.0, t, 0.0],
                strength: 2.0 + t,
                transmission: t,
                bump: 0.0,
                noise_scale: 0.0,
            };
            let glow = CString::new("Glow").unwrap();
            let hero = CString::new("Hero").unwrap();
            let img_ty = CString::new("image_texture").unwrap();
            let color = CString::new("Color").unwrap();
            let base_color = CString::new("Base Color").unwrap();
            ok(ba_scene_material(s, glow.as_ptr(), &mat, &mut mat_id));
            ok(ba_shader_node_add(s, mat_id, img_ty.as_ptr(), &mut tex_id));
            ok(ba_shader_set_image(s, mat_id, tex_id, path(png).as_ptr()));
            ok(ba_shader_link(
                s,
                mat_id,
                tex_id,
                color.as_ptr(),
                1,
                base_color.as_ptr(),
            ));
            ok(ba_scene_primitive(
                s,
                hero.as_ptr(),
                0,
                2.0,
                2.0,
                2.0,
                0,
                &mut obj_id,
            ));
            ok(ba_scene_assign(s, obj_id, mat_id));
        });
        if packed {
            engine.pack_all_external().unwrap();
        }
        engine
            .file_save_exact(root.join("test.blend").to_str().unwrap())
            .unwrap();
    }

    fn author_hero(root: &Path) {
        let mut engine = ba_core::dom::NativeEngine::new().unwrap();
        let ((), _) = ba_ffi::with_engine_scene(&mut engine, |s| unsafe {
            let mut mat_id = 0u32;
            let mut obj_id = 0u32;
            let mat = BaMaterial {
                rgb: [0.0, 0.0, 0.0],
                metallic: 0.0,
                roughness: 0.5,
                emission: [1.0, 0.5, 0.25],
                strength: 4.0,
                transmission: 0.0,
                bump: 0.0,
                noise_scale: 0.0,
            };
            let lamp = CString::new("Lamp").unwrap();
            let hero = CString::new("Hero").unwrap();
            ok(ba_scene_material(s, lamp.as_ptr(), &mat, &mut mat_id));
            ok(ba_scene_primitive(
                s,
                hero.as_ptr(),
                2,
                0.7,
                0.7,
                0.7,
                32,
                &mut obj_id,
            ));
            ok(ba_scene_assign(s, obj_id, mat_id));
            let trs = [0.0f32, 0.62, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
            ok(ba_scene_set_transform(s, obj_id, trs.as_ptr()));
            let cam_name = CString::new("Camera").unwrap();
            let cam = BaCamera {
                eye: [0.0, 0.0, 5.0],
                target: [0.0, 0.0, 0.0],
                lens_mm: 50.0,
                focus_m: 0.0,
                fstop: 0.0,
                shutter: 0.0,
                shutter_open: 0.0,
                shutter_close: 0.0,
                continuous: 0,
            };
            let mut cam_id = 0u32;
            ok(ba_camera_add(s, cam_name.as_ptr(), &cam, &mut cam_id));
            ok(ba_camera_set_active(s, cam_id));
        });
        engine
            .file_save_exact(root.join("test.blend").to_str().unwrap())
            .unwrap();
    }
    fn export(root: &Path) {
        let mut h = 0;
        unsafe {
            ok(ba_scene_open_blend(
                path(&root.join("test.blend")).as_ptr(),
                &mut h,
            ));
            ok(ba_scene_export_bsg1(
                h,
                path(&root.join("test.bsg")).as_ptr(),
                path(&root.join("test.bin")).as_ptr(),
                64,
                64,
                8,
            ));
        }
        ok(unsafe { ba_scene_free(h) });
    }
    #[derive(Clone, Debug, PartialEq)]
    struct FrameInfo {
        camera_id: Id,
        camera_name: String,
        camera_transform: [f32; 12],
        camera_motion: bool,
        lens_mm: f32,
        focus_m: f32,
        fstop: f32,
        subject_transform: [f32; 12],
        subject_motion: bool,
        prop_transform: Option<[f32; 12]>,
        prop_motion: Option<bool>,
    }

    impl FrameInfo {
        fn same_view(&self, other: &Self) -> bool {
            self.camera_name == other.camera_name
                && self.camera_transform == other.camera_transform
                && self.camera_motion == other.camera_motion
                && self.lens_mm == other.lens_mm
                && self.focus_m == other.focus_m
                && self.fstop == other.fstop
                && self.subject_transform == other.subject_transform
                && self.subject_motion == other.subject_motion
                && self.prop_transform == other.prop_transform
                && self.prop_motion == other.prop_motion
        }
    }

    #[derive(Clone, Copy)]
    struct ShotSpec {
        frame: u32,
        name: &'static str,
        eye: [f32; 3],
        target: [f32; 3],
        lens_mm: f32,
        continuous: u32,
    }

    #[derive(Clone, Copy)]
    struct CameraSpec {
        name: &'static str,
        eye: [f32; 3],
        target: [f32; 3],
        lens_mm: f32,
    }

    struct ExportPaths {
        descriptor: PathBuf,
        arena: PathBuf,
        descriptor_c: CString,
        arena_c: CString,
    }

    impl ExportPaths {
        fn new(root: &Path) -> Self {
            let descriptor = root.join("frame.bsg");
            let arena = root.join("frame.bin");
            let descriptor_c = path(&descriptor);
            let arena_c = path(&arena);
            Self {
                descriptor,
                arena,
                descriptor_c,
                arena_c,
            }
        }
    }

    fn decode_snapshot(descriptor: &[u8], arena: &[u8]) -> Snapshot {
        assert!(descriptor.len() >= 128 && &descriptor[..4] == b"BSG1");
        let count = u32::from_le_bytes(descriptor[24..28].try_into().unwrap()) as usize;
        assert_eq!(descriptor.len(), 128 + count * 64);
        let mut offset = 0usize;
        let mut payloads = Vec::new();
        for index in 0..count {
            let row = &descriptor[128 + index * 64..128 + (index + 1) * 64];
            let length = u64::from_le_bytes(row[48..56].try_into().unwrap()) as usize;
            payloads.extend_from_slice(&arena[offset..offset + length]);
            let padding = if length == 0 {
                64
            } else {
                (64 - length % 64) % 64
            };
            offset += length + padding;
        }
        assert_eq!(offset, arena.len());
        Snapshot::read_payloads(
            descriptor,
            std::io::Cursor::new(&payloads),
            payloads.len() as u64,
        )
        .unwrap()
    }

    fn snapshot_string(snapshot: &Snapshot, hash: H) -> Option<String> {
        let bytes = snapshot.bytes(hash)?;
        if bytes.len() < 8 {
            return None;
        }
        let len = u32::from_le_bytes(bytes[4..8].try_into().ok()?) as usize;
        std::str::from_utf8(bytes.get(8..8 + len)?)
            .ok()
            .map(str::to_owned)
    }

    fn entity_named(snapshot: &Snapshot, name: &str) -> Option<ba_data_abi::scene_graph::Entity> {
        ba_core::scene::entities(snapshot)
            .find(|entity| snapshot_string(snapshot, entity.name).as_deref() == Some(name))
    }

    fn assert_finite_transform(what: &str, transform: &[f32; 12]) {
        assert!(
            transform.iter().all(|value| value.is_finite()),
            "{what} has a non-finite transform: {transform:?}"
        );
    }

    fn frame_info(descriptor: &[u8], arena: &[u8], subject: &str, prop: Option<&str>) -> FrameInfo {
        let snapshot = decode_snapshot(descriptor, arena);
        let render = snapshot.render_settings();
        let camera = snapshot.camera(render.camera).expect("BSG1 render camera");
        let camera_entity = snapshot.entity(camera.entity).expect("camera entity");
        let subject_entity = entity_named(&snapshot, subject)
            .unwrap_or_else(|| panic!("missing subject entity {subject}"));
        assert_finite_transform("camera", &camera_entity.transform);
        assert_finite_transform("subject", &subject_entity.transform);
        assert!(
            camera.lens_mm.is_finite() && camera.focus_m.is_finite() && camera.fstop.is_finite(),
            "camera optics are not finite"
        );
        let (prop_transform, prop_motion) = match prop {
            Some(name) => {
                let entity = entity_named(&snapshot, name)
                    .unwrap_or_else(|| panic!("missing prop entity {name}"));
                assert_finite_transform(name, &entity.transform);
                (Some(entity.transform), Some(entity.motion != NULL))
            }
            None => (None, None),
        };
        FrameInfo {
            camera_id: render.camera,
            camera_name: snapshot_string(&snapshot, camera_entity.name).unwrap_or_default(),
            camera_transform: camera_entity.transform,
            camera_motion: camera_entity.motion != NULL,
            lens_mm: camera.lens_mm,
            focus_m: camera.focus_m,
            fstop: camera.fstop,
            subject_transform: subject_entity.transform,
            subject_motion: subject_entity.motion != NULL,
            prop_transform,
            prop_motion,
        }
    }

    fn render_info(
        scene: u64,
        frame: u32,
        paths: &ExportPaths,
        subject: &str,
        prop: Option<&str>,
    ) -> FrameInfo {
        ok(ba_scene_frame(scene, frame));
        ok(unsafe {
            ba_scene_export_bsg1(
                scene,
                paths.descriptor_c.as_ptr(),
                paths.arena_c.as_ptr(),
                32,
                32,
                1,
            )
        });
        let descriptor = fs::read(&paths.descriptor).unwrap();
        let arena = fs::read(&paths.arena).unwrap();
        frame_info(&descriptor, &arena, subject, prop)
    }

    fn standalone_scrub(
        scene: u64,
        frames: &[u32],
        paths: &ExportPaths,
        subject: &str,
        prop: Option<&str>,
    ) -> Vec<FrameInfo> {
        frames
            .iter()
            .map(|&frame| render_info(scene, frame, paths, subject, prop))
            .collect()
    }

    fn engine_scrub(
        engine: &mut NativeEngine,
        frames: &[u32],
        paths: &ExportPaths,
        subject: &str,
        prop: Option<&str>,
    ) -> Vec<FrameInfo> {
        let (infos, _) = with_engine_scene(engine, |scene| {
            frames
                .iter()
                .map(|&frame| render_info(scene, frame, paths, subject, prop))
                .collect::<Vec<_>>()
        });
        infos
    }

    fn shuffled_frames(count: usize) -> Vec<u32> {
        let mut order: Vec<u32> = (0..count as u32).collect();
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        for i in (1..order.len()).rev() {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let j = (state as usize) % (i + 1);
            order.swap(i, j);
        }
        assert_ne!(order, (0..count as u32).collect::<Vec<_>>());
        order
    }

    fn shot_camera(eye: [f32; 3], target: [f32; 3], lens_mm: f32, continuous: u32) -> BaCamera {
        BaCamera {
            eye,
            target,
            lens_mm,
            focus_m: 0.0,
            fstop: 0.0,
            shutter: 0.0,
            shutter_open: 0.0,
            shutter_close: 0.0,
            continuous,
        }
    }

    fn write_shot(scene: u64, spec: &ShotSpec) {
        let camera = shot_camera(spec.eye, spec.target, spec.lens_mm, spec.continuous);
        let name = CString::new(spec.name).unwrap();
        ok(unsafe { ba_scene_shot(scene, spec.frame, name.as_ptr(), &camera) });
    }

    fn transform_translation(transform: &[f32; 12]) -> [f32; 3] {
        [transform[3], transform[7], transform[11]]
    }

    fn transform_forward(transform: &[f32; 12]) -> [f32; 3] {
        let forward = [-transform[2], -transform[6], -transform[10]];
        let length =
            (forward[0] * forward[0] + forward[1] * forward[1] + forward[2] * forward[2]).sqrt();
        assert!(
            length.is_finite() && length > 0.5 && length < 1.5,
            "camera basis is not a unit rotation: {forward:?}"
        );
        [
            forward[0] / length,
            forward[1] / length,
            forward[2] / length,
        ]
    }

    fn direction(eye: [f32; 3], target: [f32; 3]) -> [f32; 3] {
        let vector = [target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]];
        let length = (vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]).sqrt();
        assert!(length.is_finite() && length > 1e-6);
        [vector[0] / length, vector[1] / length, vector[2] / length]
    }

    fn assert_vec3_close(actual: [f32; 3], expected: [f32; 3], tolerance: f32, what: &str) {
        for axis in 0..3 {
            let error = (actual[axis] - expected[axis]).abs();
            assert!(
                error <= tolerance,
                "{what} axis {axis}: expected {expected:?}, got {actual:?} (error {error})"
            );
        }
    }

    fn assert_camera_pose(
        info: &FrameInfo,
        eye: [f32; 3],
        forward: [f32; 3],
        lens_mm: f32,
        tolerance: f32,
    ) {
        assert_vec3_close(
            transform_translation(&info.camera_transform),
            eye,
            tolerance,
            "camera location",
        );
        assert_vec3_close(
            transform_forward(&info.camera_transform),
            forward,
            tolerance,
            "camera forward",
        );
        assert!(
            (info.lens_mm - lens_mm).abs() <= tolerance.max(1e-4),
            "camera lens: expected {lens_mm}, got {}",
            info.lens_mm
        );
    }

    fn assert_camera_matches_spec(info: &FrameInfo, spec: &ShotSpec, tolerance: f32) {
        assert_camera_pose(
            info,
            spec.eye,
            direction(spec.eye, spec.target),
            spec.lens_mm,
            tolerance,
        );
    }

    fn assert_camera_matches_camera_spec(info: &FrameInfo, spec: &CameraSpec, tolerance: f32) {
        assert_camera_pose(
            info,
            spec.eye,
            direction(spec.eye, spec.target),
            spec.lens_mm,
            tolerance,
        );
    }

    fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
        [
            a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t,
        ]
    }

    fn horizontal_forward(angle: f32) -> [f32; 3] {
        [angle.sin(), angle.cos(), 0.0]
    }

    fn forward_angle(forward: [f32; 3]) -> f32 {
        forward[0].atan2(forward[1])
    }

    fn marker_signature(engine: &NativeEngine) -> Vec<(i64, String, bool)> {
        let scene = engine.active_scene().unwrap();
        let markers = engine.collection_items(scene, "timeline_markers").unwrap();
        markers
            .into_iter()
            .map(|marker| {
                let value = engine.value(marker).unwrap();
                let frame = value.int("frame");
                let name = value.string("name").to_owned();
                let bound = engine.ptr(marker, "camera").unwrap().is_some();
                (frame, name, bound)
            })
            .collect()
    }

    fn assert_zero_cut_discontinuity(a: &FrameInfo, b: &FrameInfo) {
        let a_position = transform_translation(&a.camera_transform);
        let b_position = transform_translation(&b.camera_transform);
        let distance = ((a_position[0] - b_position[0]).powi(2)
            + (a_position[1] - b_position[1]).powi(2)
            + (a_position[2] - b_position[2]).powi(2))
        .sqrt();
        let millimetres = distance * 1000.0;
        assert!(
            distance < 1e-6,
            "cut discontinuity is {millimetres:.6} mm ({distance} m), expected 0.000 mm"
        );
        assert_eq!(format!("{millimetres:.3}"), "0.000");
        assert_vec3_close(
            transform_forward(&a.camera_transform),
            transform_forward(&b.camera_transform),
            1e-6,
            "cut camera forward",
        );
        assert!(
            (a.lens_mm - b.lens_mm).abs() < 1e-6,
            "cut lens jump: {} vs {}",
            a.lens_mm,
            b.lens_mm
        );
    }

    #[test]
    fn p_fi_6_standalone_hard_cuts_hold_exact_pose_and_lens() {
        let tmp = tempfile::tempdir().unwrap();
        let paths = ExportPaths::new(tmp.path());
        let mut scene = 0u64;
        ok(unsafe { ba_scene_new(&mut scene) });
        let mut subject = 0u32;
        ok(unsafe {
            ba_scene_primitive(scene, c"Subject".as_ptr(), 0, 1., 1., 1., 0, &mut subject)
        });
        let shots = [
            ShotSpec {
                frame: 30,
                name: "D",
                eye: [-2., 3., 4.],
                target: [0., 0., 0.],
                lens_mm: 85.,
                continuous: 0,
            },
            ShotSpec {
                frame: 11,
                name: "C",
                eye: [0., 6., 3.],
                target: [0., 0., 0.],
                lens_mm: 50.,
                continuous: 0,
            },
            ShotSpec {
                frame: 0,
                name: "A",
                eye: [-5., -5., 1.],
                target: [0., 0., 0.],
                lens_mm: 24.,
                continuous: 0,
            },
            ShotSpec {
                frame: 40,
                name: "E",
                eye: [4., -3., 2.],
                target: [0., 0., 0.],
                lens_mm: 100.,
                continuous: 0,
            },
            ShotSpec {
                frame: 10,
                name: "B",
                eye: [5., -4., 2.],
                target: [0., 0., 0.],
                lens_mm: 35.,
                continuous: 0,
            },
            ShotSpec {
                frame: 40,
                name: "E2",
                eye: [-4., 2., 3.],
                target: [0., 0., 0.],
                lens_mm: 135.,
                continuous: 0,
            },
        ];
        let mut expected = BTreeMap::new();
        for spec in &shots {
            write_shot(scene, spec);
            expected.insert(spec.frame, *spec);
        }
        let frames: Vec<u32> = (0..=64).collect();
        let forward = standalone_scrub(scene, &frames, &paths, "Subject", None);
        for (frame, info) in forward.iter().enumerate() {
            let spec = expected.range(..=frame as u32).next_back().unwrap().1;
            assert_camera_matches_spec(info, spec, 1e-4);
            assert!(!info.camera_motion);
        }
        assert_eq!(expected.get(&40).unwrap().name, "E2");
        assert_camera_matches_spec(&forward[40], expected.get(&40).unwrap(), 1e-5);
        assert_eq!(forward[40].lens_mm, 135.0);
        assert_ne!(forward[40].lens_mm, 100.0);

        for (&cut, spec) in &expected {
            if cut == 0 {
                continue;
            }
            let previous = expected.range(..cut).next_back().unwrap().1;
            let before = &forward[cut as usize - 1];
            let at = &forward[cut as usize];
            assert_camera_matches_spec(before, previous, 1e-4);
            assert_camera_matches_spec(at, spec, 1e-4);
            assert_eq!(before.lens_mm, previous.lens_mm);
            assert_eq!(at.lens_mm, spec.lens_mm);
            assert_ne!(
                before.camera_transform, at.camera_transform,
                "cut {cut} did not switch the camera pose"
            );
        }

        for (start, end) in [(0, 11), (5, 15), (16, 16), (29, 41), (60, 64)] {
            for frame in start..=end {
                let info = render_info(scene, frame, &paths, "Subject", None);
                assert_eq!(info, forward[frame as usize], "frame {frame}");
                let spec = expected.range(..=frame).next_back().unwrap().1;
                assert_camera_matches_spec(&info, spec, 1e-4);
            }
        }
        ok(unsafe { ba_scene_free(scene) });
    }

    #[test]
    fn p_fi_7_standalone_glide_interpolates_without_overshoot_and_exact_endpoints() {
        let tmp = tempfile::tempdir().unwrap();
        let paths = ExportPaths::new(tmp.path());
        let mut scene = 0u64;
        ok(unsafe { ba_scene_new(&mut scene) });
        let mut subject = 0u32;
        ok(unsafe {
            ba_scene_primitive(scene, c"Subject".as_ptr(), 0, 1., 1., 1., 0, &mut subject)
        });
        let a = ShotSpec {
            frame: 0,
            name: "A",
            eye: [0., -6., 1.],
            target: [0., 0., 1.],
            lens_mm: 35.,
            continuous: 0,
        };
        let b = ShotSpec {
            frame: 12,
            name: "B",
            eye: [6., -6., 1.],
            target: [12., 0., 1.],
            lens_mm: 75.,
            continuous: 1,
        };
        let c = ShotSpec {
            frame: 20,
            name: "C",
            eye: [0., 6., 2.],
            target: [0., 0., 2.],
            lens_mm: 50.,
            continuous: 0,
        };
        let d = ShotSpec {
            frame: 21,
            name: "D",
            eye: [0., -5., 2.],
            target: [0., 0., 2.],
            lens_mm: 60.,
            continuous: 1,
        };
        let e = ShotSpec {
            frame: 32,
            name: "E",
            eye: [-6., -5., 2.],
            target: [-12., 0., 2.],
            lens_mm: 90.,
            continuous: 1,
        };
        let f = ShotSpec {
            frame: 50,
            name: "F",
            eye: [2., 2., 3.],
            target: [0., 0., 0.],
            lens_mm: 40.,
            continuous: 0,
        };
        for spec in [e, a, f, d, b, c] {
            write_shot(scene, &spec);
        }
        let frames: Vec<u32> = (0..=60).collect();
        let forward = standalone_scrub(scene, &frames, &paths, "Subject", None);
        let angle_b = (b.target[0] - b.eye[0]).atan2(b.target[1] - b.eye[1]);
        let angle_e = (e.target[0] - e.eye[0]).atan2(e.target[1] - e.eye[1]);
        let mut previous_ab = -1.0f32;
        let mut previous_de = 0.0f32;
        for (frame, info) in forward.iter().enumerate() {
            let frame = frame as u32;
            if frame < 12 {
                let t = frame as f32 / 12.0;
                let eye = lerp3(a.eye, b.eye, t);
                let angle = angle_b * t;
                assert_camera_pose(info, eye, horizontal_forward(angle), a.lens_mm, 1e-4);
                let actual = forward_angle(transform_forward(&info.camera_transform));
                assert!(
                    actual >= -1e-4 && actual <= angle_b + 1e-4,
                    "{frame}: {actual}"
                );
                assert!(
                    actual + 1e-5 >= previous_ab,
                    "{frame}: {actual} < {previous_ab}"
                );
                previous_ab = actual;
                assert!(
                    info.camera_transform[3] >= -1e-4 && info.camera_transform[3] <= 6.0 + 1e-4
                );
            } else if frame <= 19 {
                assert_camera_matches_spec(info, &b, 1e-4);
                assert_eq!(info.lens_mm, b.lens_mm);
            } else if frame == 20 {
                assert_camera_matches_spec(info, &c, 1e-4);
                assert_eq!(info.lens_mm, c.lens_mm);
            } else if frame == 21 {
                assert_camera_matches_spec(info, &d, 1e-5);
                assert_eq!(info.lens_mm, d.lens_mm);
            } else if frame < 32 {
                let t = (frame - 21) as f32 / 11.0;
                let eye = lerp3(d.eye, e.eye, t);
                let angle = angle_e * t;
                assert_camera_pose(info, eye, horizontal_forward(angle), d.lens_mm, 1e-4);
                let actual = forward_angle(transform_forward(&info.camera_transform));
                assert!(
                    actual <= 1e-4 && actual >= angle_e - 1e-4,
                    "{frame}: {actual}"
                );
                assert!(
                    actual - 1e-5 <= previous_de,
                    "{frame}: {actual} > {previous_de}"
                );
                previous_de = actual;
                assert!(
                    info.camera_transform[3] <= 1e-4 && info.camera_transform[3] >= -6.0 - 1e-4
                );
            } else if frame <= 49 {
                assert_camera_matches_spec(info, &e, 1e-4);
                assert_eq!(info.lens_mm, e.lens_mm);
            } else {
                assert_camera_matches_spec(info, &f, 1e-4);
                assert_eq!(info.lens_mm, f.lens_mm);
            }
            assert!(!info.camera_motion);
        }
        assert_eq!(forward[11].lens_mm, 35.0);
        assert_eq!(forward[12].lens_mm, 75.0);
        assert_eq!(forward[31].lens_mm, 60.0);
        assert_eq!(forward[32].lens_mm, 90.0);
        assert_eq!(forward[12].camera_transform, forward[13].camera_transform);
        assert_eq!(forward[32].camera_transform, forward[33].camera_transform);
        assert_eq!(forward[50].camera_transform, forward[51].camera_transform);
        ok(unsafe { ba_scene_free(scene) });
    }

    fn standalone_matched_handoff(paths: &ExportPaths) {
        let mut scene = 0u64;
        ok(unsafe { ba_scene_new(&mut scene) });
        let (mut subject, mut prop) = (0u32, 0u32);
        ok(unsafe {
            ba_scene_primitive(scene, c"Subject".as_ptr(), 0, 1., 1., 1., 0, &mut subject)
        });
        ok(unsafe { ba_scene_primitive(scene, c"Prop".as_ptr(), 0, 1., 1., 1., 0, &mut prop) });
        ok(ba_scene_pose(scene, prop, 0, 0, 2.0, -1.0, 0.5));
        for (frame, x) in [(0u32, 0.0f32), (24, 6.0)] {
            ok(ba_scene_pose(scene, subject, 3, frame, x, 0.0, 0.0));
        }
        let mut matched_a = shot_camera([1., -5., 1.], [0., 0., 0.], 45., 0);
        matched_a.shutter_open = -0.9;
        matched_a.shutter_close = 0.9;
        let matched_b = matched_a;
        let mut other = shot_camera([-3., -4., 2.], [0., 0., 0.], 60., 0);
        other.shutter_open = -0.9;
        other.shutter_close = 0.9;
        for (frame, name, camera) in [
            (0u32, "CutA", &matched_a),
            (12, "CutB", &matched_b),
            (18, "CutC", &other),
        ] {
            let name = CString::new(name).unwrap();
            ok(unsafe { ba_scene_shot(scene, frame, name.as_ptr(), camera) });
        }
        let frames: Vec<u32> = (0..=24).collect();
        let forward = standalone_scrub(scene, &frames, paths, "Subject", Some("Prop"));
        for (frame, info) in forward.iter().enumerate() {
            let frame = frame as u32;
            let (eye, lens) = if frame < 18 {
                ([1., -5., 1.], 45.0)
            } else {
                ([-3., -4., 2.], 60.0)
            };
            assert_vec3_close(
                transform_translation(&info.camera_transform),
                eye,
                1e-5,
                "handoff camera location",
            );
            assert!((info.lens_mm - lens).abs() < 1e-6);
            let subject = transform_translation(&info.subject_transform);
            let expected_x = frame as f32 * 6.0 / 24.0;
            assert!(
                (subject[0] - expected_x).abs() < 1e-4,
                "frame {frame}: {subject:?}"
            );
            assert!(subject[1].abs() < 1e-5 && subject[2].abs() < 1e-5);
            assert_eq!(info.prop_transform, Some(prop_expected()));
            assert_eq!(info.prop_motion, Some(false));
            assert!(!info.camera_motion, "frame {frame} created a camera streak");
            assert!(info.subject_motion, "frame {frame} lost subject motion");
        }
        assert_eq!(forward[11].camera_transform, forward[12].camera_transform);
        assert_eq!(forward[12].camera_transform, forward[13].camera_transform);
        assert_zero_cut_discontinuity(&forward[11], &forward[12]);
        assert_zero_cut_discontinuity(&forward[12], &forward[13]);
        assert_ne!(forward[17].lens_mm, forward[18].lens_mm);
        assert!(!forward[18].camera_motion);

        let mut reversed_frames = frames.clone();
        reversed_frames.reverse();
        let mut backward =
            standalone_scrub(scene, &reversed_frames, paths, "Subject", Some("Prop"));
        backward.reverse();
        assert_eq!(backward, forward);
        let order = shuffled_frames(frames.len());
        let shuffled = standalone_scrub(scene, &order, paths, "Subject", Some("Prop"));
        let mut reordered = vec![None; frames.len()];
        for (&frame, info) in order.iter().zip(shuffled) {
            reordered[frame as usize] = Some(info);
        }
        for (frame, (expected, actual)) in forward.iter().zip(&reordered).enumerate() {
            assert_eq!(actual.as_ref().unwrap(), expected, "frame {frame}");
        }
        ok(unsafe { ba_scene_free(scene) });
    }

    fn prop_expected() -> [f32; 12] {
        let mut transform = [0.0f32; 12];
        transform[0] = 1.0;
        transform[3] = 2.0;
        transform[5] = 1.0;
        transform[7] = -1.0;
        transform[10] = 1.0;
        transform[11] = 0.5;
        transform
    }

    fn engine_matched_handoff(paths: &ExportPaths) {
        let mut engine = NativeEngine::new().unwrap();
        let specs = [
            ShotSpec {
                frame: 0,
                name: "MatchedA",
                eye: [1., -5., 1.],
                target: [0., 0., 0.],
                lens_mm: 45.,
                continuous: 0,
            },
            ShotSpec {
                frame: 12,
                name: "MatchedB",
                eye: [1., -5., 1.],
                target: [0., 0., 0.],
                lens_mm: 45.,
                continuous: 0,
            },
            ShotSpec {
                frame: 18,
                name: "Different",
                eye: [-3., -4., 2.],
                target: [0., 0., 0.],
                lens_mm: 60.,
                continuous: 0,
            },
        ];
        let ((), _) = with_engine_scene(&mut engine, |scene| {
            let (mut subject, mut prop) = (0u32, 0u32);
            ok(unsafe {
                ba_scene_primitive(scene, c"Subject".as_ptr(), 0, 1., 1., 1., 0, &mut subject)
            });
            ok(unsafe { ba_scene_primitive(scene, c"Prop".as_ptr(), 0, 1., 1., 1., 0, &mut prop) });
            ok(ba_scene_pose(scene, prop, 0, 0, 2.0, -1.0, 0.5));
            for (frame, x) in [(0u32, 0.0f32), (24, 6.0)] {
                ok(ba_scene_pose(scene, subject, 3, frame, x, 0.0, 0.0));
            }
            for spec in &specs {
                write_shot(scene, spec);
            }
        });
        engine.flush_deferred().unwrap();
        let frames: Vec<u32> = (0..=24).collect();
        let forward = engine_scrub(&mut engine, &frames, paths, "Subject", Some("Prop"));
        for (frame, info) in forward.iter().enumerate() {
            let frame = frame as u32;
            let (eye, lens) = if frame < 18 {
                ([1., -5., 1.], 45.0)
            } else {
                ([-3., -4., 2.], 60.0)
            };
            assert_vec3_close(
                transform_translation(&info.camera_transform),
                eye,
                1e-5,
                "handoff camera location",
            );
            assert!((info.lens_mm - lens).abs() < 1e-6);
            let subject = transform_translation(&info.subject_transform);
            let expected_x = frame as f32 * 6.0 / 24.0;
            assert!(
                (subject[0] - expected_x).abs() < 1e-3,
                "frame {frame}: {subject:?}"
            );
            assert_eq!(info.prop_transform, Some(prop_expected()));
        }
        assert_zero_cut_discontinuity(&forward[11], &forward[12]);
        assert_zero_cut_discontinuity(&forward[12], &forward[13]);
        assert_ne!(forward[11].camera_id, forward[12].camera_id);
        assert_ne!(forward[17].lens_mm, forward[18].lens_mm);
        let mut reversed_frames = frames.clone();
        reversed_frames.reverse();
        let mut backward = engine_scrub(
            &mut engine,
            &reversed_frames,
            paths,
            "Subject",
            Some("Prop"),
        );
        backward.reverse();
        assert_eq!(backward, forward);
        let order = shuffled_frames(frames.len());
        let shuffled = engine_scrub(&mut engine, &order, paths, "Subject", Some("Prop"));
        let mut reordered = vec![None; frames.len()];
        for (&frame, info) in order.iter().zip(shuffled) {
            reordered[frame as usize] = Some(info);
        }
        for (frame, (expected, actual)) in forward.iter().zip(&reordered).enumerate() {
            assert_eq!(actual.as_ref().unwrap(), expected, "frame {frame}");
        }
    }

    #[test]
    fn p_fi_8_matched_handoff_pose_has_zero_cut_discontinuity_and_order_independent_seek() {
        let tmp = tempfile::tempdir().unwrap();
        let paths = ExportPaths::new(tmp.path());
        standalone_matched_handoff(&paths);
        engine_matched_handoff(&paths);
    }

    #[test]
    fn p_fi_9_marker_bound_cameras_switch_persist_across_scrub_and_reopen() {
        let tmp = tempfile::tempdir().unwrap();
        let paths = ExportPaths::new(tmp.path());
        let mut engine = NativeEngine::new().unwrap();
        let camera_specs = [
            CameraSpec {
                name: "Cam0",
                eye: [0., -6., 1.],
                target: [0., 0., 0.],
                lens_mm: 24.,
            },
            CameraSpec {
                name: "Cam1",
                eye: [4., -5., 1.5],
                target: [0., 0., 0.],
                lens_mm: 35.,
            },
            CameraSpec {
                name: "Cam2",
                eye: [-4., -5., 2.],
                target: [0., 0., 0.],
                lens_mm: 50.,
            },
            CameraSpec {
                name: "Cam3",
                eye: [0., 5., 3.],
                target: [0., 0., 0.],
                lens_mm: 85.,
            },
            CameraSpec {
                name: "HiddenCam",
                eye: [10., -10., 10.],
                target: [0., 0., 0.],
                lens_mm: 135.,
            },
        ];
        let ((), _) = with_engine_scene(&mut engine, |scene| {
            let mut subject = 0u32;
            ok(unsafe {
                ba_scene_primitive(scene, c"Subject".as_ptr(), 0, 1., 1., 1., 0, &mut subject)
            });
            for spec in &camera_specs {
                let camera = shot_camera(spec.eye, spec.target, spec.lens_mm, 0);
                let name = CString::new(spec.name).unwrap();
                let mut id = 0u32;
                ok(unsafe { ba_camera_add(scene, name.as_ptr(), &camera, &mut id) });
            }
        });
        engine.flush_deferred().unwrap();
        let hidden = engine.find(Kind::Object, "HiddenCam").unwrap();
        engine.set_bool(hidden, "hide_render", true).unwrap();
        let handles: BTreeMap<&str, ba_core::dom::Handle> = camera_specs
            .iter()
            .map(|spec| (spec.name, engine.find(Kind::Object, spec.name).unwrap()))
            .collect();
        let marker_specs: &[(i32, &str, Option<&str>)] = &[
            (45, "Mid", Some("Cam1")),
            (18, "TieFirst", Some("Cam1")),
            (0, "Open", Some("Cam0")),
            (60, "DupFirst", Some("Cam2")),
            (77, "GapWide", Some("Cam0")),
            (18, "TieSecond", Some("Cam2")),
            (101, "LongC", Some("Cam3")),
            (12, "Unbound", None),
            (33, "Hidden", Some("HiddenCam")),
            (19, "Single", Some("Cam2")),
            (78, "ShortB", Some("Cam1")),
            (121, "LongB", Some("Cam1")),
            (60, "DupSecond", Some("Cam0")),
            (20, "Adjacent", Some("Cam3")),
            (139, "Tail", Some("Cam2")),
            (157, "Turn", Some("Cam0")),
            (180, "End", Some("Cam3")),
            (90, "Ninety", Some("Cam2")),
        ];
        let scene = engine.active_scene().unwrap();
        for &(frame, name, camera) in marker_specs {
            let marker = engine.timeline_marker_new(scene, name, frame).unwrap();
            let camera = camera.map(|camera| *handles.get(camera).unwrap());
            engine.set_ptr(marker, "camera", camera).unwrap();
        }
        engine.flush_deferred().unwrap();
        let before_markers = marker_signature(&engine);
        assert_eq!(before_markers.len(), 18);
        assert_eq!(
            before_markers.iter().filter(|(_, _, bound)| *bound).count(),
            17
        );
        let expected_marker_camera = |frame: u32| -> &'static str {
            match frame {
                0..=17 => "Cam0",
                18 => "Cam1",
                19 => "Cam2",
                20..=44 => "Cam3",
                45..=59 => "Cam1",
                60..=76 => "Cam2",
                77 => "Cam0",
                78..=89 => "Cam1",
                90..=100 => "Cam2",
                101..=120 => "Cam3",
                121..=138 => "Cam1",
                139..=156 => "Cam2",
                157..=179 => "Cam0",
                _ => "Cam3",
            }
        };
        let check_marker = |info: &FrameInfo, frame: u32| {
            let name = expected_marker_camera(frame);
            let spec = camera_specs.iter().find(|spec| spec.name == name).unwrap();
            assert_eq!(info.camera_name, name, "frame {frame}");
            assert_camera_matches_camera_spec(info, spec, 1e-4);
        };
        let frames: Vec<u32> = (0..192).collect();
        let forward = engine_scrub(&mut engine, &frames, &paths, "Subject", None);
        for (frame, info) in forward.iter().enumerate() {
            check_marker(info, frame as u32);
        }
        let mut reversed_frames = frames.clone();
        reversed_frames.reverse();
        let mut backward = engine_scrub(&mut engine, &reversed_frames, &paths, "Subject", None);
        backward.reverse();
        for (frame, (expected, actual)) in forward.iter().zip(&backward).enumerate() {
            assert_eq!(actual, expected, "frame {frame}");
            check_marker(actual, frame as u32);
        }
        let order = shuffled_frames(frames.len());
        let shuffled = engine_scrub(&mut engine, &order, &paths, "Subject", None);
        let mut reordered = vec![None; frames.len()];
        for (&frame, info) in order.iter().zip(shuffled) {
            reordered[frame as usize] = Some(info);
        }
        for (frame, (expected, actual)) in forward.iter().zip(&reordered).enumerate() {
            let actual = actual.as_ref().unwrap();
            assert_eq!(actual, expected, "frame {frame}");
            check_marker(actual, frame as u32);
        }

        let saved = tmp.path().join("markers.blend");
        let saved_c = path(&saved);
        let ((), _) = with_engine_scene(&mut engine, |scene| {
            ok(ba_scene_frame(scene, 41));
            ok(unsafe { ba_scene_save_blend(scene, saved_c.as_ptr()) });
        });
        drop(engine);
        let mut reopened = NativeEngine::open(&saved).unwrap();
        assert_eq!(marker_signature(&reopened), before_markers);
        let reopened_forward = engine_scrub(&mut reopened, &frames, &paths, "Subject", None);
        for (frame, (expected, actual)) in forward.iter().zip(&reopened_forward).enumerate() {
            assert!(
                expected.same_view(actual),
                "frame {frame}: reopened active camera diverged\nbefore: {expected:?}\nafter: {actual:?}"
            );
            check_marker(actual, frame as u32);
        }
    }

    #[test]
    fn p_fi_10_engine_hard_cuts_and_glide_interpolate_smoothly() {
        let tmp = tempfile::tempdir().unwrap();
        let paths = ExportPaths::new(tmp.path());
        let mut engine = NativeEngine::new().unwrap();
        let a = ShotSpec {
            frame: 0,
            name: "EngineA",
            eye: [0., -6., 1.],
            target: [0., 0., 1.],
            lens_mm: 35.,
            continuous: 0,
        };
        let b = ShotSpec {
            frame: 12,
            name: "EngineB",
            eye: [6., -6., 1.],
            target: [12., 0., 1.],
            lens_mm: 75.,
            continuous: 1,
        };
        let c = ShotSpec {
            frame: 20,
            name: "EngineC",
            eye: [0., 6., 2.],
            target: [0., 0., 2.],
            lens_mm: 50.,
            continuous: 0,
        };
        let c2 = ShotSpec {
            frame: 20,
            name: "EngineC2",
            eye: [0., 6., 2.],
            target: [0., 0., 2.],
            lens_mm: 55.,
            continuous: 0,
        };
        let d = ShotSpec {
            frame: 21,
            name: "EngineD",
            eye: [0., -5., 2.],
            target: [0., 0., 2.],
            lens_mm: 60.,
            continuous: 1,
        };
        let e = ShotSpec {
            frame: 32,
            name: "EngineE",
            eye: [-6., -5., 2.],
            target: [-12., 0., 2.],
            lens_mm: 90.,
            continuous: 1,
        };
        let f = ShotSpec {
            frame: 50,
            name: "EngineF",
            eye: [2., 2., 3.],
            target: [0., 0., 0.],
            lens_mm: 40.,
            continuous: 0,
        };
        let ((), _) = with_engine_scene(&mut engine, |scene| {
            let mut subject = 0u32;
            ok(unsafe {
                ba_scene_primitive(scene, c"Subject".as_ptr(), 0, 1., 1., 1., 0, &mut subject)
            });
            for spec in [a, b, c, c2, d, e, f] {
                write_shot(scene, &spec);
            }
        });
        engine.flush_deferred().unwrap();
        let scene = engine.active_scene().unwrap();
        let markers = engine.collection_items(scene, "timeline_markers").unwrap();
        assert_eq!(markers.len(), 6);
        let frame20_name = markers
            .iter()
            .find(|&&marker| engine.value(marker).unwrap().int("frame") == 20)
            .map(|&marker| engine.value(marker).unwrap().string("name").to_owned());
        assert_eq!(frame20_name.as_deref(), Some("EngineC2"));

        let frames: Vec<u32> = (0..=60).collect();
        let forward = engine_scrub(&mut engine, &frames, &paths, "Subject", None);
        let angle_b = (b.target[0] - b.eye[0]).atan2(b.target[1] - b.eye[1]);
        let angle_e = (e.target[0] - e.eye[0]).atan2(e.target[1] - e.eye[1]);
        let mut previous_ab = -1.0f32;
        let mut previous_de = 0.0f32;
        for (frame, info) in forward.iter().enumerate() {
            let frame = frame as u32;
            if frame < 12 {
                let t = frame as f32 / 12.0;
                let eye = lerp3(a.eye, b.eye, t);
                let angle = angle_b * t;
                let lens = a.lens_mm + (b.lens_mm - a.lens_mm) * t;
                assert_camera_pose(info, eye, horizontal_forward(angle), lens, 5e-4);
                let actual = forward_angle(transform_forward(&info.camera_transform));
                assert!(
                    actual >= -1e-4 && actual <= angle_b + 1e-4,
                    "{frame}: {actual}"
                );
                assert!(
                    actual + 1e-5 >= previous_ab,
                    "{frame}: {actual} < {previous_ab}"
                );
                previous_ab = actual;
                assert!(info.lens_mm >= a.lens_mm - 1e-4 && info.lens_mm <= b.lens_mm + 1e-4);
                assert!(
                    info.camera_transform[3] >= -1e-4 && info.camera_transform[3] <= 6.0 + 1e-4
                );
            } else if frame <= 19 {
                assert_camera_matches_spec(info, &b, 1e-4);
                assert!((info.lens_mm - b.lens_mm).abs() < 1e-4);
            } else if frame == 20 {
                assert_camera_matches_spec(info, &c2, 1e-4);
                assert!((info.lens_mm - c2.lens_mm).abs() < 1e-4);
            } else if frame == 21 {
                assert_camera_matches_spec(info, &d, 2e-4);
                assert!((info.lens_mm - d.lens_mm).abs() < 1e-4);
            } else if frame < 32 {
                let t = (frame - 21) as f32 / 11.0;
                let eye = lerp3(d.eye, e.eye, t);
                let angle = angle_e * t;
                let lens = d.lens_mm + (e.lens_mm - d.lens_mm) * t;
                assert_camera_pose(info, eye, horizontal_forward(angle), lens, 5e-4);
                let actual = forward_angle(transform_forward(&info.camera_transform));
                assert!(
                    actual <= 1e-4 && actual >= angle_e - 1e-4,
                    "{frame}: {actual}"
                );
                assert!(
                    actual - 1e-5 <= previous_de,
                    "{frame}: {actual} > {previous_de}"
                );
                previous_de = actual;
                assert!(info.lens_mm >= d.lens_mm - 1e-4 && info.lens_mm <= e.lens_mm + 1e-4);
                assert!(
                    info.camera_transform[3] <= 1e-4 && info.camera_transform[3] >= -6.0 - 1e-4
                );
            } else if frame <= 49 {
                assert_camera_matches_spec(info, &e, 1e-4);
                assert!((info.lens_mm - e.lens_mm).abs() < 1e-4);
            } else {
                assert_camera_matches_spec(info, &f, 1e-4);
                assert!((info.lens_mm - f.lens_mm).abs() < 1e-4);
            }
        }
        let id_a = forward[0].camera_id;
        let id_c = forward[20].camera_id;
        let id_f = forward[50].camera_id;
        assert_ne!(id_a, id_c);
        assert_ne!(id_c, id_f);
        assert_ne!(id_a, id_f);
        for (frame, info) in forward.iter().enumerate().take(20) {
            assert_eq!(info.camera_id, id_a, "frame {frame}");
        }
        for (frame, info) in forward.iter().enumerate().take(50).skip(20) {
            assert_eq!(info.camera_id, id_c, "frame {frame}");
        }
        for (frame, info) in forward.iter().enumerate().skip(50) {
            assert_eq!(info.camera_id, id_f, "frame {frame}");
        }
        assert_ne!(forward[19].lens_mm, forward[20].lens_mm);
        assert_ne!(forward[49].lens_mm, forward[50].lens_mm);
        assert_eq!(forward[12].camera_transform, forward[13].camera_transform);
        assert_eq!(forward[32].camera_transform, forward[33].camera_transform);
        assert_eq!(forward[50].camera_transform, forward[51].camera_transform);
    }

    #[test]
    fn p_fi_1_materials_and_errors() {
        let mut seed = 0x1827ad32u32;
        for i in 0..16 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let t = (seed & 255) as f32 / 256.;
            let tmp = tempfile::tempdir().unwrap();
            let root = tmp.path();
            let png = root.join("tex.png");
            image::RgbImage::from_pixel(2, 2, image::Rgb([seed as u8, 67, 188]))
                .save(&png)
                .unwrap();
            let packed = i % 2 == 0;
            author_glow(root, &png, t, packed);
            let bytes = fs::read(&png).unwrap();
            if packed {
                fs::remove_file(&png).unwrap();
            }
            export(root);
            let d = fs::read(root.join("test.bsg")).unwrap();
            let a = fs::read(root.join("test.bin")).unwrap();
            let mut offset = 0;
            let slabs: Vec<_> = d[128..]
                .as_chunks::<64>()
                .0
                .iter()
                .map(|row| {
                    let len = u64::from_le_bytes(row[48..56].try_into().unwrap()) as usize;
                    let slab = &a[offset..offset + len];
                    offset += len.max(1).next_multiple_of(64);
                    slab
                })
                .collect();
            let scene = Validated::new(&d, slabs).unwrap();
            let id = scene.bytes(scene.root_record().materials).unwrap()[..16]
                .try_into()
                .unwrap();
            let graph = scene.material(id).unwrap();
            let p = &graph.nodes[&1].params;
            assert_eq!(p["emission_color"], Value::F3([1., t, 0.]));
            assert_eq!(p["emission_strength"], Value::F32(2. + t));
            assert_eq!(p["transmission"], Value::F32(t));
            let link = graph
                .links
                .iter()
                .find(|l| l.inlet == "base_color" && l.dst == 1)
                .unwrap();
            let tex = &graph.nodes[&link.src];
            assert_eq!((tex.ty, link.out), ("image_texture", "color"));
            let Value::Asset(h) = tex.params["filename"] else {
                panic!()
            };
            assert_eq!(scene.bytes(h).unwrap(), bytes);
            let file = root.join("test.blend");
            let data = fs::read(&file).unwrap();
            let mut blend = ba_data_abi::blend::Blend::parse(&data).unwrap();
            let n = blend
                .materials()
                .next()
                .unwrap()
                .node_tree
                .unwrap()
                .node_by_idname("ShaderNodeTexImage")
                .unwrap()
                .old;
            let at = blend.get(n).unwrap().field("idname").unwrap().offset();
            let bad = format!("ShaderNodeBad{seed:08x}");
            blend.data_mut(n).unwrap()[at..=at + bad.len()]
                .copy_from_slice(CString::new(bad.clone()).unwrap().as_bytes_with_nul());
            fs::write(&file, blend.as_bytes()).unwrap();
            assert_eq!(
                unsafe { ba_scene_open_blend(path(&file).as_ptr(), &mut 0) },
                BaStatus::Engine
            );
            assert!(
                error().contains("Glow") && error().contains(&bad),
                "{}",
                error()
            );
        }
    }

    fn hero(root: &Path) {
        author_hero(root);
        export(root);
    }
    type Planes = BTreeMap<String, Vec<f32>>;
    fn read(exr: &Path) -> Planes {
        let layer = exr::prelude::read_first_flat_layer_from_file(exr)
            .unwrap()
            .layer_data;
        layer
            .channel_data
            .list
            .iter()
            .map(|c| {
                let pixels: Vec<_> = c.sample_data.values_as_f32().collect();
                assert_eq!(pixels.len(), 4096);
                assert!(pixels.iter().all(|p| p.is_finite()));
                (c.name.to_string(), pixels)
            })
            .collect()
    }
    fn render(root: &Path, film: u32, hold: u64) -> BaStatus {
        unsafe {
            ba_render_bsg1_with_options(
                path(Path::new(&env::var_os("BA_CYCLES_WORKER").unwrap())).as_ptr(),
                path(&root.join("test.bsg")).as_ptr(),
                path(&root.join("test.bin")).as_ptr(),
                path(&root.join("image.exr")).as_ptr(),
                c"CPU".as_ptr(),
                c"beauty,alpha,holdout,depth,normal,emission".as_ptr(),
                &BaRenderOptions {
                    transparent_film: film,
                    holdout_object_id: hold,
                },
            )
        }
    }
    #[test]
    #[ignore = "requires BA_CYCLES_WORKER"]
    fn p_fi_2_film_model() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        hero(root);
        for (film, hold) in [(0, 0), (1, 0), (0, 1), (1, 1), (2, 0)] {
            let rc = render(root, film, hold);
            if u64::from(film) + hold > 1 {
                assert_eq!(rc, BaStatus::InvalidArgument);
                continue;
            }
            ok(rc);
            let planes = read(&root.join("image.exr"));
            let (a, h) = (&planes["alpha"], &planes["holdout"]);
            assert_eq!(a, &planes["beauty.A"]);
            assert!(a.iter().chain(h).all(|p| (0.0..=1.0).contains(p)));
            assert!(a.contains(&1.) && h.contains(&0.));
            assert_eq!(a.contains(&0.), film == 1 || hold == 1);
            if hold == 1 {
                assert!(h.contains(&1.));
                assert!(a.iter().zip(h).all(|(a, h)| *h == 1. - a));
            } else {
                assert!(h.iter().all(|v| *v == 0.));
            }
        }
    }
    #[test]
    #[ignore = "requires BA_CYCLES_WORKER"]
    fn p_fi_3_linear_exr() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        hero(root);
        ok(render(root, 1, 0));
        let p = read(&root.join("image.exr"));
        let a = &p["beauty.A"];
        assert!(a[..2048].iter().sum::<f32>() > a[2048..].iter().sum());
        assert!(a.iter().any(|&v| v > 0. && v < 1.));
        assert!(p["beauty.R"].iter().any(|&v| v > 1.));
        for (i, &coverage) in a.iter().enumerate() {
            assert!((p["emission.R"][i] - 4. * coverage).abs() < 0.001);
            if coverage == 0. {
                assert_eq!(p["beauty.R"][i], 0.);
            }
        }
        assert!(p["depth"].contains(&65504.) && p["depth"].iter().any(|&d| d > 0. && d < 10.));
        assert!(
            p["depth"]
                .iter()
                .all(|&d| exr::prelude::f16::from_f32(d).is_finite())
        );
        assert_ne!(p["normal.R"], p["normal.G"]);
        assert_ne!(p["normal.G"], p["normal.B"]);
        assert!(p["normal.R"].iter().any(|&x| x < 0.));
        assert!(p["normal.R"].iter().any(|&x| x > 0.));
    }

    fn run(cmd: &mut Command) -> String {
        let result = cmd.output().unwrap();
        assert!(
            result.status.success(),
            "{cmd:?}: {}",
            String::from_utf8_lossy(&result.stderr)
        );
        String::from_utf8(result.stdout).unwrap()
    }

    #[test]
    #[ignore = "requires BA_BIN and BA_CYCLES_WORKER; BA_FFI_LIB on macOS"]
    fn p_fi_4_discovery_and_cold_info() {
        let worker = env::var_os("BA_CYCLES_WORKER").unwrap();
        let cli = env::var_os("BA_BIN").unwrap();
        let help = run(Command::new(&worker).arg("--help"));
        assert_eq!(help, run(Command::new(&worker).arg("-h")));
        for flag in [
            "--aovs",
            "--transparent-film",
            "--holdout-object",
            "--depth-bg",
            "--denoise",
            "--oidn",
        ] {
            assert!(help.contains(flag));
        }
        let features = run(Command::new(&worker).arg("--features"));
        assert!(run(Command::new(&worker).args(["--version", "--features"])).ends_with(&features));
        assert_eq!(
            features.trim(),
            "features=aovs,bake,serve,motion,hair,volume,external_lease"
        );
        assert!(
            run(Command::new(&cli).arg("--help"))
                .lines()
                .take(5)
                .any(|l| l.contains("--native-strict"))
        );
        for (exe, flags, available) in [
            (&worker, &[][..], true),
            (&worker, &["--native"], true),
            (&worker, &["--native-strict"], true),
            (&worker, &["--native", "--no-start"], true),
            (&cli, &[], false),
        ] {
            let tmp = tempfile::tempdir().unwrap();
            let stdout = run(Command::new(&cli)
                .env("BA_CYCLES_WORKER", exe)
                .env("BAKU_RUNTIME_DIR", tmp.path())
                .args(flags)
                .args(["--session", "cold", "session.info"]));
            let info: serde_json::Value = serde_json::from_str(&stdout).unwrap();
            assert_eq!(info["libbaku_loaded"], false);
            assert_eq!(info["build"]["lib"], "");
            let status = &info["cycles_worker"];
            assert_eq!(status["available"], available);
            if !available {
                assert!(
                    status["error"]
                        .as_str()
                        .unwrap()
                        .contains("--version --features")
                );
            }
            assert!(!tmp.path().join("native/session-cold/active").exists());
        }
        // Explicit daemon-only options must still route, but never in strict
        // mode. Use a marker executable so this gate needs no legacy runtime.
        #[cfg(unix)]
        for option in ["--digest", "--producer"] {
            use std::os::unix::fs::PermissionsExt;
            let tmp = tempfile::tempdir().unwrap();
            let stub = tmp.path().join("stub");
            let marker = tmp.path().join("stub.called");
            fs::write(&stub, "#!/bin/sh\n: > \"$0.called\"\nexit 1\n").unwrap();
            fs::set_permissions(&stub, fs::Permissions::from_mode(0o700)).unwrap();
            for strict in [true, false] {
                let mut cmd = Command::new(&cli);
                if strict {
                    cmd.arg("--native-strict");
                }
                let out = cmd
                    .env("BAKU_DAEMON_BIN", &stub)
                    .env("BAKU_RUNTIME_DIR", tmp.path())
                    .args(["--session", "cold", "session.info", option, "true"])
                    .output()
                    .unwrap();
                assert!(!out.status.success());
                assert_eq!(marker.exists(), !strict);
                assert!(!tmp.path().join("native/session-cold/active").exists());
            }
        }
        #[cfg(target_os = "macos")]
        assert!(
            run(Command::new("otool")
                .arg("-D")
                .arg(env::var_os("BA_FFI_LIB").unwrap()))
            .lines()
            .any(|l| l == "@rpath/libba_ffi.dylib")
        );
        let tmp = tempfile::tempdir().unwrap();
        hero(tmp.path());
        run(Command::new(&worker).current_dir(tmp.path()).args([
            "--scene",
            "test.bsg",
            "--arena",
            "test.bin",
            "--aovs",
            "beauty,depth",
            "--out-exr",
            "alt.exr",
            "--depth-bg",
            "42",
            "--denoise",
        ]));
        let alt = read(&tmp.path().join("alt.exr"));
        assert!(alt["depth"].contains(&42.) && !alt["depth"].contains(&65504.));
    }

    #[test]
    #[ignore = "requires BA_BIN and a compute adapter"]
    fn p_fi_5_repeat_solve() {
        let tmp = tempfile::tempdir().unwrap();
        let solve = |name: &str| {
            let dir = tmp.path().join(name);
            run(Command::new(env::var_os("BA_BIN").unwrap())
                .args([
                    "--native-strict",
                    "fluid",
                    "solve",
                    "--scene",
                    "blood_spray",
                    "--frames",
                    "4",
                    "--particles",
                    "60000",
                    "--format",
                    "obj",
                    "--out-dir",
                ])
                .arg(&dir));
            (1..=4)
                .map(|i| {
                    let bytes = fs::read(dir.join(format!("frame_{i:04}.obj"))).unwrap();
                    assert!(bytes.windows(3).any(|v| v == b"\nf "));
                    Sha256::digest(bytes)
                })
                .collect::<Vec<_>>()
        };
        let a = solve("a");
        assert!(a.windows(2).all(|f| f[0] != f[1]));
        assert_eq!(a, solve("b"));
    }
}
