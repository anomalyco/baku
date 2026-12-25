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

/// Points of all four curves with their handles, and the rest of the settings.
struct Curves {
    settings: BaViewCurves,
    points: Vec<BaCurvePoint>,
}

impl Curves {
    fn new(tone: u32, extend: u32, levels: [[f32; 3]; 2], curves: [&[(f32, f32, u32)]; 4]) -> Self {
        let settings = BaViewCurves {
            struct_size: size_of::<BaViewCurves>() as u32,
            tone,
            extend,
            counts: curves.map(|c| c.len() as u32),
            black_level: levels[0],
            white_level: levels[1],
        };
        let points = curves.concat();
        let points = points.into_iter().map(|(x, y, handle)| BaCurvePoint { x, y, handle });
        Self { settings, points: points.collect() }
    }

    /// Straight up to 0.5, then bending towards white, which it reaches at 8.
    fn roll_off() -> Self {
        let bent = |x: f32| {
            let t = (x - 0.5) / 0.5;
            0.5 + 0.5 * t * (1.0 + t / 225.0) / (1.0 + t)
        };
        let mut points = vec![(0.0, 0.0, BA_CURVE_VECTOR), (0.5, 0.5, BA_CURVE_VECTOR)];
        points.extend([0.6, 0.75, 1.0, 1.5, 2.5, 4.0, 8.0].map(|x| (x, bent(x), BA_CURVE_AUTO)));
        let levels = [[0.0; 3], [1.0; 3]];
        Self::new(BA_TONE_FILMLIKE, BA_CURVE_HORIZONTAL, levels, [&[], &[], &[], &points])
    }

    /// Every channel another way, with levels, and handles of all kinds.
    fn graded() -> Self {
        let (auto, clamped, vector) = (BA_CURVE_AUTO, BA_CURVE_AUTO_CLAMPED, BA_CURVE_VECTOR);
        let red = [(0.0, 0.05, auto), (0.3, 0.45, clamped), (0.6, 0.5, clamped), (1.0, 0.9, auto)];
        let green = [(0.0, 0.0, vector), (0.4, 0.3, vector), (1.0, 1.0, vector)];
        let combined = [(-0.2, 0.0, auto), (0.5, 0.6, auto), (1.2, 1.1, auto)];
        let levels = [[0.02, 0.0, 0.01], [0.9, 1.2, 1.0]];
        Self::new(BA_TONE_STANDARD, BA_CURVE_EXTRAPOLATED, levels, [&red, &green, &[], &combined])
    }

    fn set(&self, scene: u64) -> BaStatus {
        unsafe { ba_scene_set_view_curves(scene, &self.settings, self.points.as_ptr(), self.points.len()) }
    }

    /// Sets the same in Blender, through its own names.
    fn python(&self) -> String {
        let mut points = self.points.iter();
        let mut out = format!(
            "import bpy\ns = bpy.context.scene\nv = s.view_settings\nv.view_transform = 'Standard'\nv.use_curve_mapping = True\nm = v.curve_mapping\n\
             m.use_clip = False\nm.tone = '{}'\nm.extend = '{}'\nm.black_level = {:?}\nm.white_level = {:?}\n",
            ["STANDARD", "FILMLIKE"][self.settings.tone as usize],
            ["EXTRAPOLATED", "HORIZONTAL"][self.settings.extend as usize],
            self.settings.black_level,
            self.settings.white_level,
        );
        for (i, &count) in self.settings.counts.iter().enumerate() {
            let curve: Vec<_> = points.by_ref().take(count as usize).collect();
            for (k, p) in curve.iter().enumerate() {
                let handle = ["AUTO", "AUTO_CLAMPED", "VECTOR"][p.handle as usize];
                // Two points are there already.
                let at = if k < 2 { format!("points[{k}]") } else { format!("points.new({}, {})", p.x, p.y) };
                out += &format!("p = m.curves[{i}].{at}; p.location = ({}, {}); p.handle_type = '{handle}'\n", p.x, p.y);
            }
        }
        out + "m.update()\n"
    }
}

/// Eight glowing squares side by side, dark to far above white, two of them coloured.
const GLOWS: [[f32; 3]; 8] = [
    [0.02; 3],
    [0.18; 3],
    [0.45; 3],
    [0.8; 3],
    [1.6; 3],
    [6.0; 3],
    [2.4, 1.1, 0.5],
    [0.1, 0.6, 1.9],
];

unsafe fn glowing(scene: u64) {
    for (i, rgb) in GLOWS.into_iter().enumerate() {
        let name = CString::new(format!("Glow{i}")).unwrap();
        let mut look = DIM;
        (look.emission, look.strength) = (rgb, 1.0);
        let (mut id, mut mesh) = (0u32, 0u32);
        // The picture is 1.8 m wide: four of its 32 pixels to a square.
        let (x, w) = (-0.9 + 0.225 * i as f32, 0.225);
        let xyz = [x, -1.0, 0.0, x + w, -1.0, 0.0, x + w, 1.0, 0.0, x, 1.0, 0.0];
        unsafe {
            ok(ba_scene_material(scene, name.as_ptr(), &look, &mut id), "glow");
            ok(
                ba_scene_add_mesh(scene, name.as_ptr(), xyz.as_ptr(), 4, [0u32, 1, 2, 0, 2, 3].as_ptr(), 2, &mut mesh),
                "square",
            );
        }
        ok(ba_scene_assign(scene, mesh, id), "assign");
    }
    unsafe { camera(scene) };
    // Nothing but the glow: any other light brings noise.
    ok(ba_scene_sky(scene, 0.0, 0.0, 0.0), "sky");
    let view = BaColorConfig {
        view_transform: c"Standard".as_ptr(),
        look: std::ptr::null(),
        exposure: 0.0,
        gamma: 1.0,
    };
    ok(unsafe { ba_scene_set_color_config(scene, &view) }, "view");
}

/// The curves as the renderer gets them from a scene, none if it has none.
fn curves_for_render(engine: &NativeEngine) -> Option<Vec<u8>> {
    let snapshot = engine.snapshot();
    let assets = ba_core::scene::rebuild(&snapshot).unwrap().assets.0;
    let mut found = (assets.into_values()).filter(|a| a.starts_with(b"BAVIEW01")).map(|a| a.to_vec());
    let curves = found.next();
    assert_eq!(found.next(), None, "curves twice");
    curves
}

#[test]
fn view_curves_are_part_of_the_scene_and_of_its_file() {
    for curves in [Curves::roll_off(), Curves::graded()] {
        let mut engine = NativeEngine::new().unwrap();
        ba_ffi::with_engine_scene(&mut engine, |scene| unsafe { glowing(scene) });
        assert_eq!(curves_for_render(&engine), None);
        let plain = engine.exact_save().to_vec();
        // Off is what a scene is already: not a byte changes.
        ba_ffi::with_engine_scene(&mut engine, |scene| {
            ok(unsafe { ba_scene_set_view_curves(scene, std::ptr::null(), std::ptr::null(), 0) }, "off");
        });
        assert_eq!(engine.exact_save(), plain);

        ba_ffi::with_engine_scene(&mut engine, |scene| ok(curves.set(scene), "curves"));
        let set = curves_for_render(&engine).expect("the renderer gets no curves");
        let reopened = NativeEngine::from_bytes(engine.exact_save()).unwrap();
        assert!(curves_for_render(&reopened).as_ref() == Some(&set), "the file has other curves");

        // Setting them again replaces them, and nothing piles up.
        let size = engine.exact_save().len();
        ba_ffi::with_engine_scene(&mut engine, |scene| ok(curves.set(scene), "again"));
        assert_eq!(engine.exact_save().len(), size);
        assert!(curves_for_render(&engine).as_ref() == Some(&set));

        // The view set anew without curves keeps them; turned off, they are gone.
        ba_ffi::with_engine_scene(&mut engine, |scene| unsafe {
            let view = BaColorConfig {
                view_transform: c"AgX".as_ptr(),
                look: std::ptr::null(),
                exposure: 0.5,
                gamma: 1.0,
            };
            ok(ba_scene_set_color_config(scene, &view), "view");
        });
        assert!(curves_for_render(&engine).as_ref() == Some(&set));
        ba_ffi::with_engine_scene(&mut engine, |scene| {
            ok(unsafe { ba_scene_set_view_curves(scene, std::ptr::null(), std::ptr::null(), 0) }, "off");
        });
        assert_eq!(curves_for_render(&engine), None);

        // A standalone scene renders and saves the same.
        let dir = tempfile::tempdir().unwrap();
        let path = |name: &str| CString::new(dir.path().join(name).to_str().unwrap()).unwrap();
        let mut scene = 0u64;
        unsafe {
            ok(ba_scene_new(&mut scene), "new");
            glowing(scene);
            ok(curves.set(scene), "standalone curves");
            ok(ba_scene_save_blend(scene, path("s.blend").as_ptr()), "save");
            ok(ba_scene_export_bsg1(scene, path("s.bsg").as_ptr(), path("s.bin").as_ptr(), 32, 32, 1), "export");
            ba_scene_free(scene);
        }
        let saved = NativeEngine::open(dir.path().join("s.blend")).unwrap();
        assert!(curves_for_render(&saved).as_ref() == Some(&set), "the standalone file has other curves");
        assert_eq!(saved.scene_color_settings().view, "Standard");
        let arena = std::fs::read(dir.path().join("s.bin")).unwrap();
        assert!(arena.windows(set.len()).any(|w| w == set), "the export has other curves");
    }
}

#[test]
fn bad_view_curves_are_refused_with_the_reason() {
    let line = |points: &[(f32, f32, u32)]| {
        Curves::new(0, 0, [[0.0; 3], [1.0; 3]], [&[], points, &[], &[]])
    };
    let changed = |change: &dyn Fn(&mut Curves)| {
        let mut curves = line(&[(0.0, 0.0, 0), (1.0, 1.0, 0)]);
        change(&mut curves);
        curves
    };
    let cases = [
        (line(&[(0.5, 0.5, 0)]), "the green curve needs two points or more"),
        (line(&[(0.0, 0.0, 0), (0.7, 0.5, 0), (0.4, 1.0, 0)]), "point 2 of the green curve, at x 0.4, does not lie right of the one before"),
        (line(&[(0.0, 0.0, 0), (0.0, 1.0, 0)]), "point 1 of the green curve"),
        (line(&[(0.0, f32::NAN, 0), (1.0, 1.0, 0)]), "point 0 of the green curve is not a finite number"),
        (line(&[(0.0, 0.0, 3), (1.0, 1.0, 0)]), "unknown handle of the curve point at x 0"),
        (line(&[(0.0, 0.0, 0), (1.0, 1e20, 0)]), "too steep or too large"),
        (changed(&|c| c.settings.tone = 2), "unknown tone"),
        (changed(&|c| c.settings.extend = 7), "unknown extend"),
        (changed(&|c| c.settings.counts[3] = 5), "add up to 7, but 2 points are given"),
        (changed(&|c| c.settings.white_level[2] = 0.0), "the white level of blue, 0, is not above its black level, 0"),
        (changed(&|c| c.settings.struct_size = 8), "struct_size"),
    ];
    let mut engine = NativeEngine::new().unwrap();
    let before = engine.exact_save().to_vec();
    let mut standalone = 0u64;
    ok(unsafe { ba_scene_new(&mut standalone) }, "new");
    let refuse = |scene: u64| {
        for (curves, reason) in &cases {
            assert_eq!(curves.set(scene), BaStatus::InvalidArgument, "{reason}");
            let message = ba_ffi::last_error_string();
            assert!(message.contains(reason), "{message:?} does not say {reason:?}");
        }
    };
    ba_ffi::with_engine_scene(&mut engine, refuse);
    assert_eq!(engine.exact_save(), before, "a refused curve changed the scene");
    refuse(standalone);
    unsafe { ba_scene_free(standalone) };
}

/// Blender reads the saved curves as those a script set, a file made by Blender gives the
/// renderer the same ones, and the pictures are alike.
#[test]
fn view_curves_are_those_of_blender() {
    let Some(blender) = stock_blender() else {
        return;
    };
    for curves in [Curves::roll_off(), Curves::graded()] {
        let dir = tempfile::tempdir().unwrap();
        // The same curves, made by Blender itself.
        let own = dir.path().join("own.blend");
        let script = curves.python() + &format!("bpy.ops.wm.save_as_mainfile(filepath={:?})", own.to_str().unwrap());
        let run = Command::new(&blender)
            .env_remove("LD_LIBRARY_PATH")
            .env_remove("BLENDER_SYSTEM_RESOURCES")
            .args(["-b", "--factory-startup", "--python-exit-code", "1", "--python-expr", &script])
            .output()
            .unwrap();
        assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
        let theirs = curves_for_render(&NativeEngine::open(&own).unwrap()).unwrap();
        let mut engine = NativeEngine::new().unwrap();
        ba_ffi::with_engine_scene(&mut engine, |scene| unsafe {
            glowing(scene);
            ok(curves.set(scene), "curves");
        });
        assert!(curves_for_render(&engine).unwrap() == theirs, "a file with the same curves renders otherwise");

        let mut check = String::from(
            "m = s.view_settings.curve_mapping\nassert s.view_settings.use_curve_mapping\n\
             near = lambda a, b: all(abs(x - y) < 1e-6 for x, y in zip(a, b))\n",
        );
        check += &format!(
            "assert (m.tone, m.extend) == ('{}', '{}'), (m.tone, m.extend)\n\
             assert near(m.black_level, {:?}) and near(m.white_level, {:?})\n",
            ["STANDARD", "FILMLIKE"][curves.settings.tone as usize],
            ["EXTRAPOLATED", "HORIZONTAL"][curves.settings.extend as usize],
            curves.settings.black_level,
            curves.settings.white_level,
        );
        let mut points = curves.points.iter();
        for (i, &count) in curves.settings.counts.iter().enumerate().filter(|c| *c.1 > 0) {
            let want: Vec<_> = (points.by_ref().take(count as usize))
                .map(|p| format!("(({}, {}), '{}')", p.x, p.y, ["AUTO", "AUTO_CLAMPED", "VECTOR"][p.handle as usize]))
                .collect();
            check += &format!(
                "got = [(p.location[:], p.handle_type) for p in m.curves[{i}].points]\nwant = [{}]\n\
                 assert len(got) == len(want) and all(near(a[0], b[0]) and a[1] == b[1] for a, b in zip(got, want)), got\n",
                want.join(", ")
            );
        }
        let blender_shows = in_blender(
            blender.clone(),
            |scene| unsafe {
                glowing(scene);
                ok(curves.set(scene), "curves");
            },
            &check,
        );
        // As elsewhere: without a worker there is nothing to render with.
        if std::env::var_os("BA_CYCLES_WORKER").is_none() {
            continue;
        }
        let png = CString::new(dir.path().join("baku.png").to_str().unwrap()).unwrap();
        let film = BaFilm { width: 32, height: 32, samples: 4, columns: 0, shutter: 0.0 };
        ba_ffi::with_engine_scene(&mut engine, |scene| {
            ok(unsafe { ba_scene_render(scene, &film, c"CPU".as_ptr(), &1, 1, png.as_ptr()) }, "render");
        });
        let baku_shows = image::open(png.to_str().unwrap()).unwrap().to_rgb8();
        for i in 0..GLOWS.len() as u32 {
            let at = |picture: &image::RgbImage| {
                let (width, height) = picture.dimensions();
                picture[((i * 4 + 2) * width / 32, height / 2)]
            };
            let (a, b) = (at(&baku_shows), at(&blender_shows));
            let apart = (0..3).map(|c| a[c].abs_diff(b[c])).max().unwrap();
            assert!(apart <= 1, "square {i}: {a:?} here, {b:?} in Blender");
        }
    }
}
