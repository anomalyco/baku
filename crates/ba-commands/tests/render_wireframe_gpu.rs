//! render.frame and render.contact_sheet with preset "wireframe": Workbench clay with every edge
//! drawn by Freestyle. The render shows dark edge lines over the clay, and the scene comes back
//! exactly as it was: the canonical digest (which covers the scene's shading, Freestyle settings,
//! line sets and line styles) and direct reads of every field the preset writes, with no line
//! style or line set left behind.
//!
//! GPU-backed, so #[ignore]d like the RS-11 suite. Run with:
//!
//! cargo test -p ba-commands --features script --test render_wireframe_gpu -- --ignored --test-threads=1

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, GpuMode};
use ba_spec::SpecRegistry;
use blender_sys::BlenderEngine;
use serde_json::{Value, json};
use std::path::PathBuf;

/// A bright subdivided cube in front of a camera, flat object-colour shading (so a plain
/// workbench render has no dark pixels), Freestyle off, and one line set of the scene's own with
/// its own line style, which the preset must switch off and leave alone.
const SCENE: &str = r#"
const sc = C.scene;
for (const o of [...D.objects]) D.objects.remove(o, {do_unlink: true});
bpy.ops.mesh.primitive_cube_add({location: [0, 0, 0]});
const cube = C.active_object;
cube.color = [1, 1, 1, 1];
const sub = cube.modifiers.new("Sub", "SUBSURF");
sub.levels = 1;
sub.render_levels = 1;
const cam = D.objects.new("Cam", D.cameras.new("Cam"));
sc.collection.objects.link(cam);
cam.location = [3.2, -3.2, 2.4];
cam.rotation_euler = [1.1, 0, 0.785];
sc.camera = cam;
const s = sc.display.shading;
s.type = "SOLID";
s.light = "FLAT";
s.color_type = "OBJECT";
s.single_color = [0.2, 0.4, 0.6];
s.show_cavity = false;
s.show_object_outline = false;
s.show_shadows = false;
s.show_xray = false;
sc.view_settings.view_transform = "Standard";
sc.render.use_freestyle = false;
const fs = C.view_layer.freestyle_settings;
fs.crease_angle = 2.0;
const own = fs.linesets.length ? fs.linesets[0] : fs.linesets.new("Own");
own.linestyle = D.linestyles.new("UserStyle");
own.show_render = true;
return D.objects.length;
"#;

/// Every field the preset writes and every data-block it adds or removes, read as an author sees
/// them.
const READS: &str = r#"
const sc = C.scene, s = sc.display.shading;
return {
  shading: {
    type: s.type, light: s.light, color_type: s.color_type,
    single_color: Array.from(s.single_color), show_xray: s.show_xray,
    show_shadows: s.show_shadows, show_cavity: s.show_cavity,
    show_object_outline: s.show_object_outline,
    object_outline_color: Array.from(s.object_outline_color),
  },
  use_freestyle: sc.render.use_freestyle,
  layers: sc.view_layers.map(vl => {
    const fs = vl.freestyle_settings;
    return {
      name: vl.name, use_freestyle: vl.use_freestyle, mode: fs.mode,
      crease_angle: fs.crease_angle, use_culling: fs.use_culling,
      as_render_pass: fs.as_render_pass, active_index: fs.linesets.active_index,
      linesets: fs.linesets.map(l => ({
        name: l.name, show_render: l.show_render,
        linestyle: l.linestyle ? l.linestyle.name : null,
      })),
    };
  }),
  linestyles: D.linestyles.map(l => [l.name, l.users]),
};
"#;

struct Harness {
    eng: BlenderEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    cfg: BaConfig,
    dir: PathBuf,
}

impl Harness {
    fn new() -> Self {
        let eng = BlenderEngine::init_default(true).expect("ba_init(GPU) failed");
        let dir = std::env::temp_dir().join(format!("ba_wireframe_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create test dir");
        // A private slot file keeps the test out of a real daemon's GPU queue.
        let cfg = BaConfig {
            gpu: GpuMode::On,
            gpu_slot_prefix: Some(dir.join("slot")),
            gpu_min_free_mib: 0,
            ..BaConfig::default()
        };
        Self {
            eng,
            handlers: HandlerRegistry::new(),
            specs: SpecRegistry::load_all(),
            state: SessionState::new(format!("teartest-wireframe-{}", std::process::id())),
            cfg,
            dir,
        }
    }

    fn ok(&mut self, cmd: &str, params: Value) -> Value {
        let res = self
            .handlers
            .dispatch(
                cmd,
                &params,
                &self.eng,
                &mut self.state,
                &mut self.cfg,
                &self.specs,
            )
            .unwrap_or_else(|e| panic!("{cmd} {params} failed: {e:?}"));
        let errors = ba_spec::validate_params(&res, &self.specs.get(cmd).unwrap().result_schema);
        assert!(
            errors.is_empty(),
            "{cmd} result vs schema: {errors:?}\n{res}"
        );
        res
    }

    /// The canonical digest and the direct reads of what the preset touches.
    fn checkpoint(&mut self) -> Value {
        let digest = self.ok("session.info", json!({"digest": true}))["digest"].clone();
        let reads = self.ok("script.run", json!({"code": READS}))["result"].clone();
        json!({"digest": digest, "reads": reads})
    }
}

/// Pixels darker than a quarter of full luma: edge lines, never the flat-lit white cube or the
/// grey background.
fn dark_pixels(path: &std::path::Path) -> usize {
    let image = image::open(path).expect("decode render").to_rgb8();
    image
        .pixels()
        .filter(|p| {
            let [r, g, b] = p.0.map(f32::from);
            0.2126 * r + 0.7152 * g + 0.0722 * b < 64.0
        })
        .count()
}

#[test]
#[ignore = "needs GPU"]
fn wireframe_draws_edges_and_restores_the_scene_exactly() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut h = Harness::new();
    h.ok("session.reset", json!({"width": 320, "height": 180}));
    h.ok("script.run", json!({"code": SCENE}));
    let before = h.checkpoint();

    // The plain workbench render of this scene has no dark pixels to mistake for edges.
    let plain = h.dir.join("workbench.png");
    h.ok(
        "render.frame",
        json!({"path": plain, "preset": "workbench", "attach": "none"}),
    );
    let plain_dark = dark_pixels(&plain);

    let wire = h.dir.join("wireframe.png");
    let frame = h.ok(
        "render.frame",
        json!({"path": wire, "preset": "wireframe", "attach": "none"}),
    );
    assert_eq!(frame["engine"], "BLENDER_WORKBENCH", "{frame}");
    assert_eq!(frame["stats"]["is_blank"], false, "{frame}");
    let wire_dark = dark_pixels(&wire);
    assert!(
        wire_dark > plain_dark + 300,
        "no edge lines: {wire_dark} dark pixels in the wireframe render, {plain_dark} in workbench"
    );
    assert_eq!(
        h.checkpoint(),
        before,
        "render.frame preset wireframe did not restore the scene"
    );

    let sheet = h.ok(
        "render.contact_sheet",
        json!({
            "path": h.dir.join("sheet.png"),
            "detail": true,
            "frames": [1],
            "preset": "wireframe",
            "tile_width": 160,
            "tile_height": 90,
            "cache": false,
        }),
    );
    assert_eq!(sheet["engine"], "BLENDER_WORKBENCH", "{sheet}");
    assert_eq!(
        h.checkpoint(),
        before,
        "render.contact_sheet preset wireframe did not restore the scene"
    );
}
