//! What the C API writes to disk has to be readable by the programs that open it.

use ba_core::dom::NativeEngine;
use ba_ffi::*;
use std::{ffi::CString, path::PathBuf, process::Command};

fn ok(status: BaStatus, what: &str) {
    let error = unsafe { std::ffi::CStr::from_ptr(ba_last_error()) };
    assert_eq!(status, BaStatus::Ok, "{what}: {error:?}");
}

const DIM: BaMaterial = BaMaterial {
    rgb: [0.0; 3],
    metallic: 0.0,
    roughness: 1.0,
    emission: [0.0; 3],
    strength: 1.0,
    transmission: 0.0,
    bump: 0.0,
    noise_scale: 1.0,
};

/// A square of 2 m at height `z`, facing up, with UVs from corner to corner.
unsafe fn square(scene: u64, name: &str, z: f32, material: u32) {
    let xyz = [-1.0f32, -1.0, z, 1.0, -1.0, z, 1.0, 1.0, z, -1.0, 1.0, z];
    let uv = [0.0f32, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0];
    let name = CString::new(name).unwrap();
    let mut mesh = 0u32;
    unsafe {
        ok(
            ba_scene_add_mesh(
                scene,
                name.as_ptr(),
                xyz.as_ptr(),
                4,
                [0u32, 1, 2, 0, 2, 3].as_ptr(),
                2,
                &mut mesh,
            ),
            "mesh",
        );
        ok(ba_scene_uv(scene, mesh, uv.as_ptr(), 6), "uv");
    }
    ok(ba_scene_assign(scene, mesh, material), "assign");
}

/// Looks straight down on a square at height 0 and fills the frame with it.
unsafe fn camera(scene: u64) {
    let view = BaCamera {
        eye: [0.0, -0.001, 2.5],
        target: [0.0; 3],
        lens_mm: 50.0,
        focus_m: 0.0,
        fstop: 0.0,
        shutter: 0.0,
        shutter_open: 0.0,
        shutter_close: 0.0,
        continuous: 0,
    };
    let mut camera = 0u32;
    unsafe {
        ok(
            ba_camera_add(scene, c"View".as_ptr(), &view, &mut camera),
            "camera",
        );
    }
    ok(ba_camera_set_active(scene, camera), "active camera");
}

unsafe fn material(scene: u64, name: &str) -> u32 {
    let name = CString::new(name).unwrap();
    let mut id = 0u32;
    ok(
        unsafe { ba_scene_material(scene, name.as_ptr(), &DIM, &mut id) },
        "material",
    );
    id
}

/// `BA_STOCK_BLENDER`, else `~/opt/blender/blender`. None when it is not installed.
fn stock_blender() -> Option<PathBuf> {
    let path = std::env::var_os("BA_STOCK_BLENDER").map_or_else(
        || Some(std::env::home_dir()?.join("opt/blender/blender")),
        |path| Some(path.into()),
    )?;
    let found = path.is_file().then_some(path);
    if found.is_none() {
        eprintln!("skipped: stock Blender is not installed");
    }
    found
}

/// Save what `build` makes, open it in Blender, run `check` there and render 32x32 pixels.
fn in_blender(blender: PathBuf, build: impl FnOnce(u64), check: &str) -> image::RgbImage {
    let dir = tempfile::tempdir().unwrap();
    let mut engine = NativeEngine::new().unwrap();
    let ((), edited) = ba_ffi::with_engine_scene(&mut engine, build);
    assert!(edited);
    let blend = dir.path().join("saved.blend");
    std::fs::write(&blend, engine.exact_save()).unwrap();
    let setup = "import bpy; s = bpy.context.scene; s.render.engine = 'CYCLES'; \
                 s.cycles.samples = 4; s.cycles.use_denoising = False; \
                 s.render.resolution_x = s.render.resolution_y = 32; \
                 s.render.resolution_percentage = 100";
    let run = Command::new(blender)
        .env_remove("LD_LIBRARY_PATH")
        .env_remove("BLENDER_SYSTEM_RESOURCES")
        .args(["-b", "--factory-startup", "--disable-autoexec"])
        .arg(&blend)
        .args(["--python-exit-code", "1", "--python-expr"])
        .arg(format!("{setup}\n{check}"))
        .arg("-o")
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
    image::open(dir.path().join("out1.png")).unwrap().to_rgb8()
}

#[test]
fn blender_opens_and_renders_a_saved_image_texture() {
    let Some(blender) = stock_blender() else {
        return;
    };
    let files = tempfile::tempdir().unwrap();
    let texture = files.path().join("halves.png");
    image::RgbImage::from_fn(8, 8, |x, _| image::Rgb(if x < 4 { [255, 0, 0] } else { [0, 255, 0] }))
        .save(&texture)
        .unwrap();
    let texture = CString::new(texture.to_str().unwrap()).unwrap();
    let picture = in_blender(
        blender,
        |scene| unsafe {
            const EMISSION: u32 = 4;
            let glow = material(scene, "Glow");
            ok(
                ba_scene_map(scene, glow, EMISSION, texture.as_ptr(), 1.0),
                "emission map",
            );
            square(scene, "Square", 0.0, glow);
            camera(scene);
        },
        "s.view_settings.view_transform = 'Standard'",
    );
    let (left, right) = (picture[(6, 16)], picture[(26, 16)]);
    assert!(
        left[0] > 200 && left[1] < 40 && right[0] < 40 && right[1] > 200,
        "the texture does not spread over the surface: {left:?} {right:?}"
    );
}

/// Texture nodes and materials read back as Blender's own new ones do.
#[test]
fn blender_reads_saved_texture_nodes_and_materials_as_its_own() {
    let Some(blender) = stock_blender() else {
        return;
    };
    let picture = in_blender(
        blender,
        |scene| unsafe {
            let mat = material(scene, "Textures");
            for kind in [
                c"image_texture",
                c"environment_texture",
                c"sky_texture",
                c"noise_texture",
                c"voronoi_texture",
                c"wave_texture",
                c"magic_texture",
                c"brick_texture",
                c"gradient_texture",
                c"gabor_texture",
                c"white_noise_texture",
            ] {
                let mut node = 0u32;
                ok(
                    ba_shader_node_add(scene, mat, kind.as_ptr(), &mut node),
                    "texture node",
                );
            }
            let (mut checker, mut glow) = (0u32, 0u32);
            ok(
                ba_shader_node_add(scene, mat, c"checker_texture".as_ptr(), &mut checker),
                "checker",
            );
            ok(
                ba_shader_node_add(scene, mat, c"emission".as_ptr(), &mut glow),
                "emission",
            );
            ok(
                ba_shader_link(
                    scene,
                    mat,
                    checker,
                    c"color".as_ptr(),
                    glow,
                    c"color".as_ptr(),
                ),
                "link",
            );
            ok(
                ba_shader_output(scene, mat, c"surface".as_ptr(), glow, c"emission".as_ptr()),
                "output",
            );
            square(scene, "Square", 0.0, mat);
            camera(scene);
        },
        "s.view_settings.view_transform = 'Standard'
def fields(value):
    out = {}
    for p in value.bl_rna.properties:
        if p.type in ('POINTER', 'COLLECTION') or p.identifier == 'rna_type': continue
        v = getattr(value, p.identifier)
        out[p.identifier] = tuple(v) if getattr(p, 'is_array', False) else v
    return out
saved = bpy.data.materials['Textures']
own = bpy.data.materials.new('Own')
assert saved.use_transparent_shadow == own.use_transparent_shadow
textures = [n for n in saved.node_tree.nodes if n.type not in ('BSDF_PRINCIPLED', 'OUTPUT_MATERIAL', 'EMISSION')]
assert len(textures) == 12
for node in textures:
    assert node.bl_idname != 'NodeUndefined', node.name
    fresh = own.node_tree.nodes.new(node.bl_idname)
    for part in ('texture_mapping', 'color_mapping'):
        if hasattr(fresh, part):
            a, b = fields(getattr(node, part)), fields(getattr(fresh, part))
            assert a == b, (node.name, part, a, b)",
    );
    let shades: std::collections::HashSet<_> = picture.pixels().map(|p| p[0] > 180).collect();
    assert_eq!(shades.len(), 2, "the checker pattern is missing");
}

/// Light passes a clear surface, and the view keeps its look, exposure and gamma.
#[test]
fn blender_lights_through_clear_surfaces_and_keeps_the_view() {
    let Some(blender) = stock_blender() else {
        return;
    };
    let picture = in_blender(
        blender,
        |scene| unsafe {
            let (floor, clear) = (material(scene, "Floor"), material(scene, "Clear"));
            const PRINCIPLED: u32 = 1;
            ok(
                ba_shader_set_vec(
                    scene,
                    floor,
                    PRINCIPLED,
                    c"base_color".as_ptr(),
                    [0.8f32; 3].as_ptr(),
                ),
                "floor colour",
            );
            let mut glass = 0u32;
            ok(
                ba_shader_node_add(scene, clear, c"transparent_bsdf".as_ptr(), &mut glass),
                "transparent",
            );
            ok(
                ba_shader_output(scene, clear, c"surface".as_ptr(), glass, c"BSDF".as_ptr()),
                "output",
            );
            square(scene, "Floor", 0.0, floor);
            square(scene, "Cover", 0.5, clear);
            let sun = BaLight {
                kind: 2,
                eye: [0.0, 0.0, 9.0],
                target: [0.0; 3],
                rgb: [1.0; 3],
                energy: 3.0,
                size: 0.0,
                kelvin: 0.0,
                angle: 1.0,
                blend: 0.0,
            };
            let mut id = 0u32;
            ok(ba_scene_add_light(scene, &sun, &mut id), "sun");
            camera(scene);
            let view = BaColorConfig {
                view_transform: c"AgX".as_ptr(),
                look: c"AgX - Medium High Contrast".as_ptr(),
                exposure: 0.5,
                gamma: 1.25,
            };
            ok(ba_scene_set_color_config(scene, &view), "view");
        },
        "v = s.view_settings
assert (v.view_transform, v.look) == ('AgX', 'AgX - Medium High Contrast'), (v.view_transform, v.look)
assert (v.exposure, v.gamma) == (0.5, 1.25), (v.exposure, v.gamma)
for m in s.world.node_tree.nodes if s.world and s.world.node_tree else []:
    if m.type == 'BACKGROUND': m.inputs['Strength'].default_value = 0",
    );
    let floor = picture[(16, 16)];
    assert!(floor[1] > 120, "the clear surface casts a solid shadow: {floor:?}");
}
/// The four quarters of the picture of a floor in two halves, lit from above through a
/// board that shades its upper half: upper left, upper right, lower left, lower right.
unsafe fn linked_floor(scene: u64, links: u32, objects: &[&str], exclude: u32) {
    let floor = unsafe { material(scene, "Floor") };
    const PRINCIPLED: u32 = 1;
    unsafe {
        ok(
            ba_shader_set_vec(
                scene,
                floor,
                PRINCIPLED,
                c"base_color".as_ptr(),
                [0.8f32; 3].as_ptr(),
            ),
            "floor colour",
        );
        let mut ids = Vec::new();
        // The board hangs above the camera.
        for (name, [x0, y0, x1, y1], z) in [
            ("Left", [-1.0f32, -1.0, 0.0, 1.0], 0.0f32),
            ("Right", [0.0, -1.0, 1.0, 1.0], 0.0),
            ("Board", [-2.0, 0.0, 2.0, 2.0], 4.0),
        ] {
            let xyz = [x0, y0, z, x1, y0, z, x1, y1, z, x0, y1, z];
            let label = CString::new(name).unwrap();
            let (tris, mut mesh) = ([0u32, 1, 2, 0, 2, 3], 0u32);
            ok(
                ba_scene_add_mesh(
                    scene,
                    label.as_ptr(),
                    xyz.as_ptr(),
                    4,
                    tris.as_ptr(),
                    2,
                    &mut mesh,
                ),
                "mesh",
            );
            ok(ba_scene_assign(scene, mesh, floor), "assign");
            if objects.contains(&name) {
                ids.push(mesh);
            }
        }
        let sun = BaLight {
            kind: 2,
            eye: [0.0, 0.0, 9.0],
            target: [0.0; 3],
            rgb: [1.0; 3],
            energy: 3.0,
            size: 0.0,
            kelvin: 0.0,
            angle: 1.0,
            blend: 0.0,
        };
        let mut light = 0u32;
        ok(ba_scene_add_light(scene, &sun, &mut light), "sun");
        camera(scene);
        if links != 0 {
            ok(
                ba_light_link(scene, light, links, ids.as_ptr(), ids.len(), exclude),
                "link",
            );
        }
    }
}

/// A light leaves out objects and shadows, here and in a file that Blender opens.
#[test]
fn lights_reach_the_objects_they_are_linked_to() {
    const DARK: &str = "for m in s.world.node_tree.nodes if s.world and s.world.node_tree else []:
    if m.type == 'BACKGROUND': m.inputs['Strength'].default_value = 0";
    let quarters = |picture: &image::RgbImage| {
        [(8, 8), (24, 8), (8, 24), (24, 24)].map(|at| u8::from(picture[at][1] > 100))
    };
    let blender = stock_blender();
    let worker = std::env::var_os("BA_CYCLES_WORKER").is_some();
    if !worker {
        eprintln!("skipped our own picture: BA_CYCLES_WORKER is not set");
    }
    for (links, objects, exclude, lit) in [
        (0, &[][..], 0, [0, 0, 1, 1]),
        (BA_LINK_LIGHT, &["Right"][..], 0, [0, 0, 0, 1]),
        (BA_LINK_LIGHT, &["Right"], 1, [0, 0, 1, 0]),
        (BA_LINK_SHADOW, &["Board"], 1, [1, 1, 1, 1]),
        (BA_LINK_SHADOW, &["Board"], 0, [0, 0, 1, 1]),
        (BA_LINK_SHADOW, &["Left"], 0, [1, 1, 1, 1]),
        (BA_LINK_LIGHT | BA_LINK_SHADOW, &["Left"], 0, [1, 0, 1, 0]),
        (BA_LINK_LIGHT, &[], 1, [0, 0, 1, 1]),
    ] {
        let what = format!("links {links}, objects {objects:?}, exclude {exclude}");
        if let Some(blender) = &blender {
            let picture = in_blender(
                blender.clone(),
                |scene| unsafe { linked_floor(scene, links, objects, exclude) },
                DARK,
            );
            assert_eq!(quarters(&picture), lit, "Blender: {what}");
        }
        if worker {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("own.png");
            let png = CString::new(path.to_str().unwrap()).unwrap();
            let film = BaFilm {
                width: 32,
                height: 32,
                samples: 4,
                columns: 0,
                shutter: 0.0,
            };
            let mut engine = NativeEngine::new().unwrap();
            ba_ffi::with_engine_scene(&mut engine, |scene| unsafe {
                linked_floor(scene, links, objects, exclude);
                let frame = 1u32;
                ok(
                    ba_scene_render_ex(scene, &film, c"CPU".as_ptr(), &frame, 1, 1, png.as_ptr()),
                    "render",
                );
            });
            let picture = image::open(path).unwrap().to_rgb8();
            assert_eq!(quarters(&picture), lit, "Baku: {what}");
        }
    }
}

#[test]
fn light_links_refuse_what_they_cannot_do() {
    let mut engine = NativeEngine::new().unwrap();
    ba_ffi::with_engine_scene(&mut engine, |scene| unsafe {
        linked_floor(scene, 0, &[], 0);
        let ids = [0u32, 99];
        for (light, links, count, exclude, what) in [
            (0, 0, 1, 0, "BA_LINK_"),
            (0, 4, 1, 0, "BA_LINK_"),
            (0, BA_LINK_LIGHT, 1, 2, "exclude"),
            (0, BA_LINK_LIGHT, 0, 0, "needs an object"),
            (0, BA_LINK_LIGHT, 2, 0, "object"),
            (7, BA_LINK_LIGHT, 1, 0, "light"),
        ] {
            let status = ba_light_link(scene, light, links, ids.as_ptr(), count, exclude);
            let error = std::ffi::CStr::from_ptr(ba_last_error()).to_str().unwrap();
            assert_ne!(status, BaStatus::Ok);
            assert!(error.contains(what), "{error}");
        }
    });
}
