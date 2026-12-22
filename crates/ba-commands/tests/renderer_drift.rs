//! render.frame, render.contact_sheet and render.sequence must leave the scene exactly as they
//! found it: the canonical content digest (session.info digest=true, the saved-bytes digest the
//! contact-sheet tile cache keys on) is identical before and after each call, and so are the
//! per-call states the digest deliberately leaves out (scene.camera, camera-bound markers and
//! the current frame) and the render settings the calls override.
//!
//! This drives the handlers on one GPU engine with a real EEVEE/Workbench render, so a
//! renderer-side write that is not put back shows up as a digest (or read) difference instead of
//! only being checked on the mirror's patched IDs. The negative cases are the validation errors
//! that reject a call before it writes; the drop guards cover the rest.
//!
//! GPU-backed, so #[ignore]d like the RS-11 suite. Run with:
//!
//! cargo test -p ba-commands --test renderer_drift -- --ignored --test-threads=1

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, CommandError, ErrorCode, GpuMode};
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::{Value, json};
use std::path::PathBuf;

/// A lit cube, two cameras, one unbound marker outside the scene range (so an automatic
/// sheet is a per-camera sheet and not a shot sheet), and render/frame settings that every
/// override below differs from.
const SCENE: &str = r#"
const sc = C.scene;
for (const o of [...D.objects]) D.objects.remove(o, {do_unlink: true});
sc.world = sc.world || D.worlds.new("World");
sc.world.use_nodes = true;
sc.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.05;
bpy.ops.mesh.primitive_cube_add({location: [0, 0, 1]});
const cube = C.active_object;
cube.name = "Cube";
const mat = D.materials.new("Mat");
mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = [0.8, 0.3, 0.1, 1];
cube.data.materials.append(mat);
for (const name of ["CamA", "CamB"]) {
  const cam = D.objects.new(name, D.cameras.new(name));
  sc.collection.objects.link(cam);
  cam.location = name === "CamA" ? [2, -6, 3] : [-2, -6, 3];
  cam.rotation_euler = [1.2, 0, name === "CamA" ? 0.3 : -0.3];
}
sc.camera = D.objects.get("CamA");
sc.timeline_markers.new("Late", {frame: 50});
const r = sc.render;
r.engine = "BLENDER_EEVEE";
r.resolution_x = 64;
r.resolution_y = 36;
r.resolution_percentage = 100;
r.film_transparent = false;
r.use_file_extension = false;
r.filepath = "//out/frame_";
r.use_simplify = false;
r.simplify_subdivision_render = 0;
r.image_settings.file_format = "JPEG";
r.image_settings.color_mode = "RGB";
sc.eevee.taa_render_samples = 3;
sc.cycles.samples = 5;
sc.cycles.device = "CPU";
sc.frame_start = 1;
sc.frame_end = 4;
sc.frame_current = 2;
sc.frame_subframe=0.25;
sc.view_settings.view_transform = "Standard";
return D.objects.length;
"#;

/// Everything a render call may touch that the digest does not cover, plus the render settings
/// it does. Read through the binding so a guard's RNA write is seen exactly as an author sees it.
const READS: &str = r#"
const sc = C.scene, r = sc.render, im = r.image_settings;
return {
  camera: sc.camera ? sc.camera.name : null,
  frame_current: sc.frame_current,
  subframe: sc.frame_subframe,
  frame_start: sc.frame_start,
  frame_end: sc.frame_end,
  frame_step: sc.frame_step,
  resolution: [r.resolution_x, r.resolution_y, r.resolution_percentage],
  engine: r.engine,
  film_transparent: r.film_transparent,
  eevee_samples: sc.eevee.taa_render_samples,
  cycles_samples: sc.cycles.samples,
  cycles_device: sc.cycles.device,
  file_format: im.file_format,
  color_mode: im.color_mode,
  use_file_extension: r.use_file_extension,
  filepath: r.filepath,
  use_simplify: r.use_simplify,
  simplify_subdivision_render: r.simplify_subdivision_render,
  use_persistent_data: r.use_persistent_data,
  view_transform: sc.view_settings.view_transform,
  markers: sc.timeline_markers.map(m => ({
    name: m.name, frame: m.frame, camera: m.camera ? m.camera.name : null,
  })),
};
"#;

struct Harness {
    eng: NativeEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    cfg: BaConfig,
    dir: PathBuf,
}

impl Harness {
    fn new(tag: &str) -> Self {
        let eng = NativeEngine::init_default(true).expect("ba_init(GPU) failed");
        let dir =
            std::env::temp_dir().join(format!("ba_renderer_drift_{tag}_{}", std::process::id()));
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
            state: SessionState::new(format!("teartest-renderer-drift-{}", std::process::id())),
            cfg,
            dir,
        }
    }

    fn call(&mut self, cmd: &str, params: Value) -> Result<Value, CommandError> {
        let res = self.handlers.dispatch(
            cmd,
            &params,
            &mut self.eng,
            &mut self.state,
            &mut self.cfg,
            &self.specs,
        )?;
        let errors = ba_spec::validate_params(&res, &self.specs.get(cmd).unwrap().result_schema);
        assert!(
            errors.is_empty(),
            "{cmd} result vs schema: {errors:?}\n{res}"
        );
        Ok(res)
    }

    fn ok(&mut self, cmd: &str, params: Value) -> Value {
        self.call(cmd, params.clone())
            .unwrap_or_else(|e| panic!("{cmd} {params} failed: {e:?}"))
    }

    /// A bpy program's result.
    fn run(&mut self, code: &str) -> Value {
        self.ok("script.run", json!({"code": code}))["result"].clone()
    }

    /// The canonical digest and the direct reads that cover what it leaves out.
    fn checkpoint(&mut self) -> Value {
        let digest = self.ok("session.info", json!({"digest": true}))["digest"].clone();
        let reads = self.run(READS);
        json!({"digest": digest, "reads": reads})
    }
}

fn assert_restored(h: &mut Harness, before: &Value, what: &str) {
    let after = h.checkpoint();
    assert_eq_with_diff(&after, before, what);
}

/// assert_eq with both checkpoints printed, since one differing digest or read says which
/// setting the call failed to put back.
fn assert_eq_with_diff(after: &Value, before: &Value, what: &str) {
    assert_eq!(
        after, before,
        "{what} did not restore the scene\nbefore: {before:#}\nafter:  {after:#}"
    );
}

#[test]
#[ignore = "needs GPU"]
fn render_calls_restore_the_scene_exactly() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut h = Harness::new("restore");
    h.ok("session.reset", json!({"width": 64, "height": 36}));
    h.ok("script.run", json!({"code": SCENE}));
    let before = h.checkpoint();

    // Sensitivity: the digest really covers the render settings these calls override, so a
    // mismatch below is an unrestored write and not a digest blind spot. (Scene.camera,
    // camera-bound markers and frame_current are outside the digest by design; the direct
    // reads cover those.)
    h.run(
        "const r = C.scene.render;\
         r.resolution_x = 80;\
         r.use_simplify = true;\
         r.simplify_subdivision_render = 2;\
         r.film_transparent = true;\
         C.scene.eevee.taa_render_samples = 7;\
         return 1;",
    );
    let edited = h.checkpoint();
    assert_ne!(
        edited["digest"], before["digest"],
        "the digest must change when the render settings it covers change"
    );
    h.run(
        "const r = C.scene.render;\
         r.resolution_x = 64;\
         r.use_simplify = false;\
         r.simplify_subdivision_render = 0;\
         r.film_transparent = false;\
         C.scene.eevee.taa_render_samples = 3;\
         return 1;",
    );
    assert_eq!(
        h.checkpoint(),
        before,
        "the sensitivity edit did not put the scene back"
    );

    // render.frame: engine and Simplify through a preview preset, plus camera, frame, size,
    // samples and film overrides.
    let frame_path = h.dir.join("frame.png");
    let frame = h.ok(
        "render.frame",
        json!({
            "path": frame_path,
            "preset": "workbench",
            "frame": 3,
            "camera": "CamB",
            "width": 32,
            "height": 18,
            "samples": 1,
            "film_transparent": true,
        }),
    );
    assert_eq!(frame["camera"], "CamB", "{frame}");
    assert_eq!(frame["camera_source"], "override", "{frame}");
    assert_eq!(frame["frame"], 3, "{frame}");
    assert_eq!(frame["engine"], "BLENDER_WORKBENCH", "{frame}");
    assert_eq!(frame["device"], "GPU", "{frame}");
    assert_eq!(frame["simplify_subdiv"], 0, "{frame}");
    assert!(frame_path.is_file(), "the frame was not written: {frame}");
    assert_restored(&mut h, &before, "render.frame");

    // A camera that is not a camera is refused before any render starts, and changes nothing.
    let err = h
        .call(
            "render.frame",
            json!({"path": frame_path, "camera": "Cube"}),
        )
        .expect_err("a mesh is not a camera");
    assert_eq!(err.code, ErrorCode::ValidationError, "{err:?}");
    assert!(err.message.contains("not a camera"), "{err:?}");
    assert_restored(&mut h, &before, "a refused render.frame");

    // render.contact_sheet: an automatic per-camera sheet (two cameras, one tile each through
    // CameraOverride) with tile size and samples overrides.
    let sheet = h.ok(
        "render.contact_sheet",
        json!({
            "path": h.dir.join("sheet.png"),
            "detail": true,
            "tile_width": 32,
            "tile_height": 18,
            "samples": 1,
            "preset": "scene",
        }),
    );
    assert_eq!(sheet["source"], "cameras", "{sheet}");
    assert_eq!(sheet["frames"], json!([2, 2]), "{sheet}");
    assert_eq!(sheet["engine"], "BLENDER_EEVEE", "{sheet}");
    assert_restored(&mut h, &before, "render.contact_sheet");

    // A sheet whose labels do not match its tiles is refused, and changes nothing.
    let err = h
        .call(
            "render.contact_sheet",
            json!({
                "frames": [2, 2],
                "labels": ["only one"],
                "tile_width": 32,
                "tile_height": 18,
            }),
        )
        .expect_err("one label for two tiles");
    assert_eq!(err.code, ErrorCode::ValidationError, "{err:?}");
    assert!(err.message.contains("'labels'"), "{err:?}");
    assert_restored(&mut h, &before, "a refused render.contact_sheet");

    // render.sequence: two one-frame chunks, size/samples/range overrides; it also forces PNG
    // output and the file extension while it runs, which the restored JPEG/RGB scene shows.
    let seq_dir = h.dir.join("sequence");
    let sequence = h.ok(
        "render.sequence",
        json!({
            "out_dir": seq_dir,
            "detail": true,
            "frame_start": 1,
            "frame_end": 2,
            "chunk_size": 1,
            "width": 64,
            "height": 36,
            "percentage": 50,
            "samples": 1,
        }),
    );
    assert_eq!(sequence["frame_count"], 2, "{sequence}");
    assert_eq!(sequence["frames_rendered"], 2, "{sequence}");
    assert_eq!(sequence["engine"], "BLENDER_EEVEE", "{sequence}");
    assert_eq!(sequence["device"], "GPU", "{sequence}");
    assert_eq!(sequence["resolution"], json!([64, 36, 50]), "{sequence}");
    assert_eq!(sequence["samples"], 1, "{sequence}");
    for frame in [1, 2] {
        let path = seq_dir.join(format!("frame_{frame:04}.png"));
        assert!(
            path.is_file(),
            "{} was not written: {sequence}",
            path.display()
        );
    }
    assert_restored(&mut h, &before, "render.sequence");

    // An empty or inverted range is refused, and changes nothing.
    let err = h
        .call(
            "render.sequence",
            json!({"out_dir": seq_dir, "frame_start": 4, "frame_end": 1}),
        )
        .expect_err("an inverted range");
    assert_eq!(err.code, ErrorCode::ValidationError, "{err:?}");
    assert!(err.message.contains("frame_end"), "{err:?}");
    assert_restored(&mut h, &before, "a refused render.sequence");

    // Suspected drift, not asserted here: the shim's RenderSettingsGuard captures r.cfra but not
    // r.subframe, while ba_render_frame sets r.subframe = 0 and the frame-list/anim renders move
    // the frame. The digest zeroes r.subframe by design, so a nonzero scene.frame_subframe would
    // be lost by these calls and only a direct read would see it.

    let _ = std::fs::remove_dir_all(&h.dir);
}
