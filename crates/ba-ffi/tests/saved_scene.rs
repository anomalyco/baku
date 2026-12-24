//! What the C API writes to disk has to be readable by the programs that open it.

use ba_core::dom::NativeEngine;
use ba_ffi::*;
use std::{ffi::CString, path::PathBuf, process::Command};

fn ok(status: BaStatus, what: &str) {
    let error = unsafe { std::ffi::CStr::from_ptr(ba_last_error()) };
    assert_eq!(status, BaStatus::Ok, "{what}: {error:?}");
}

/// A triangle in front of an active camera. Returns the triangle.
unsafe fn triangle_and_camera(scene: u64) -> u32 {
    let xyz = [-9.0f32, -9.0, 0.0, 9.0, -9.0, 0.0, 0.0, 9.0, 0.0];
    let (mut triangle, mut camera) = (0u32, 0u32);
    let view = BaCamera {
        eye: [0.0, -0.1, 3.0],
        target: [0.0; 3],
        lens_mm: 50.0,
        focus_m: 0.0,
        fstop: 0.0,
        shutter: 0.0,
        shutter_open: 0.0,
        shutter_close: 0.0,
        continuous: 0,
    };
    unsafe {
        ok(
            ba_scene_add_mesh(
                scene,
                c"Triangle".as_ptr(),
                xyz.as_ptr(),
                3,
                [0u32, 1, 2].as_ptr(),
                1,
                &mut triangle,
            ),
            "mesh",
        );
        ok(
            ba_camera_add(scene, c"View".as_ptr(), &view, &mut camera),
            "camera",
        );
    }
    ok(ba_camera_set_active(scene, camera), "active camera");
    triangle
}

/// `BA_STOCK_BLENDER`, else `~/opt/blender/blender`. None when it is not installed.
fn stock_blender() -> Option<PathBuf> {
    let path = std::env::var_os("BA_STOCK_BLENDER").map_or_else(
        || Some(std::env::home_dir()?.join("opt/blender/blender")),
        |path| Some(path.into()),
    )?;
    path.is_file().then_some(path)
}

#[test]
fn blender_opens_and_renders_a_saved_image_texture() {
    let Some(blender) = stock_blender() else {
        eprintln!("skipped: stock Blender is not installed");
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let texture = dir.path().join("red.png");
    image::RgbImage::from_pixel(4, 4, image::Rgb([255, 0, 0]))
        .save(&texture)
        .unwrap();
    let texture = CString::new(texture.to_str().unwrap()).unwrap();

    let mut engine = NativeEngine::new().unwrap();
    let ((), edited) = ba_ffi::with_engine_scene(&mut engine, |scene| unsafe {
        let triangle = triangle_and_camera(scene);
        let black = BaMaterial {
            rgb: [0.0; 3],
            metallic: 0.0,
            roughness: 1.0,
            emission: [0.0; 3],
            strength: 1.0,
            transmission: 0.0,
            bump: 0.0,
            noise_scale: 1.0,
        };
        let mut material = 0u32;
        ok(
            ba_scene_material(scene, c"Glow".as_ptr(), &black, &mut material),
            "material",
        );
        const EMISSION: u32 = 4;
        ok(
            ba_scene_map(scene, material, EMISSION, texture.as_ptr(), 1.0),
            "emission map",
        );
        ok(ba_scene_assign(scene, triangle, material), "assign");
    });
    assert!(edited);
    let blend = dir.path().join("textured.blend");
    std::fs::write(&blend, engine.exact_save()).unwrap();

    let run = Command::new(blender)
        .env_remove("LD_LIBRARY_PATH")
        .env_remove("BLENDER_SYSTEM_RESOURCES")
        .args(["-b", "--factory-startup", "--disable-autoexec"])
        .arg(&blend)
        .args([
            "--python-exit-code",
            "1",
            "--python-expr",
            "import bpy; s = bpy.context.scene; s.render.engine = 'CYCLES'; s.cycles.samples = 1; \
             s.cycles.use_denoising = False; s.render.resolution_x = s.render.resolution_y = 16; \
             s.render.resolution_percentage = 100; s.view_settings.view_transform = 'Standard'",
            "-o",
        ])
        .arg(dir.path().join("out#"))
        .args(["-F", "PNG", "-f", "1", "--", "--cycles-device", "CPU"])
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}\n{}{}",
        run.status,
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    let pixel = image::open(dir.path().join("out1.png")).unwrap().to_rgb8()[(8, 8)];
    assert!(
        pixel[0] > 200 && pixel[1] < 40 && pixel[2] < 40,
        "the texture is missing from Blender's picture: {pixel:?}"
    );
}