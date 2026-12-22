//! Audit regressions: orthographic camera.fit centring, alpha-aware blank images, the
//! daemon build notice, and the compositor unlinked-image warning.
//!
//! One Blender per process, so the scene cases share one test; the build notice helper is
//! pure and runs on its own.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, CommandError, Response};
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::{Value, json};

fn f(value: &Value) -> f64 {
    value
        .as_f64()
        .unwrap_or_else(|| panic!("not a number: {value}"))
}

fn close(value: &Value, want: f64, tol: f64, what: &str) {
    let got = f(value);
    assert!((got - want).abs() <= tol, "{what}: {got} != {want}");
}

struct T {
    eng: NativeEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    cfg: BaConfig,
}

impl T {
    fn call(&mut self, cmd: &str, params: Value) -> Result<Value, CommandError> {
        self.handlers.dispatch(
            cmd,
            &params,
            &mut self.eng,
            &mut self.state,
            &mut self.cfg,
            &self.specs,
        )
    }

    fn ok(&mut self, cmd: &str, params: Value) -> Value {
        self.call(cmd, params.clone())
            .unwrap_or_else(|e| panic!("{cmd} {params} failed: {e:?}"))
    }

    fn script(&mut self, code: &str) -> Value {
        self.ok("script.run", json!({"code": code}))["result"].clone()
    }

    fn validate_codes(&mut self) -> Vec<String> {
        self.ok("scene.validate", json!({}))["issues"]
            .as_array()
            .cloned()
            .unwrap_or_default()
            .iter()
            .filter_map(|issue| issue["code"].as_str().map(str::to_string))
            .collect()
    }
}

/// Transparent bounding box of a rendered PNG, in 0..1 frame coordinates.
fn alpha_bbox(path: &str) -> Option<[f64; 4]> {
    let img = image::open(path)
        .unwrap_or_else(|e| panic!("open {path}: {e}"))
        .to_rgba8();
    let (w, h) = img.dimensions();
    let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0u32, 0u32);
    for (x, y, px) in img.enumerate_pixels() {
        if px[3] > 8 {
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x);
            y1 = y1.max(y);
        }
    }
    if x0 == u32::MAX {
        return None;
    }
    // Image rows run top-down; frame coordinates bottom-up.
    Some([
        x0 as f64 / w as f64,
        1.0 - (y1 + 1) as f64 / h as f64,
        (x1 + 1) as f64 / w as f64,
        1.0 - y0 as f64 / h as f64,
    ])
}

/// The `daemon_stale` helper injects on any build mismatch (including a daemon predating the
/// field), and stays out of the way when the builds match.
#[test]
fn daemon_build_mismatch_is_reported_not_blocking() {
    let cli = "aaaaaaa";
    for daemon in [Some("bbbbbbb"), None] {
        let resp = match daemon {
            Some(build) => {
                Response::ok(Some("r".into()), json!({"ok": true}), 1.0).with_build(build)
            }
            None => Response::ok(Some("r".into()), json!({"ok": true}), 1.0),
        };
        let mut value = serde_json::to_value(&resp).expect("response JSON");
        assert_eq!(value["build"], json!(daemon), "the wire carries the build");
        ba_mcp::result::attach_daemon_stale(&mut value, resp.build.as_deref(), cli, "hero");
        assert_eq!(
            value["daemon_stale"]["daemon"],
            json!(daemon.unwrap_or("unknown"))
        );
        assert_eq!(value["daemon_stale"]["cli"], cli);
        let hint = value["daemon_stale"]["hint"].as_str().unwrap();
        // Commits do not say which build is older: both remedies are named.
        assert!(
            hint.contains("ba daemon restart --session hero")
                && hint.contains("ba CLI / MCP server"),
            "{hint}"
        );
        assert_eq!(value["ok"], true, "the result is unchanged otherwise");
    }

    // Matching builds: no key at all, so normal output keeps its schema.
    let mut value = json!({"ok": true});
    ba_mcp::result::attach_daemon_stale(&mut value, Some(cli), cli, "hero");
    assert!(value.get("daemon_stale").is_none(), "{value}");
}

#[test]
fn ortho_fit_centres_blank_images_and_compositor_warning() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut t = T {
        eng: NativeEngine::init_default(false).expect("ba_init failed"),
        handlers: HandlerRegistry::new(),
        specs: SpecRegistry::load_all(),
        state: SessionState::new("teartest-audit-fit-blank-build"),
        cfg: BaConfig {
            gpu: ba_protocol::GpuMode::Off,
            cycles_device: "CPU".into(),
            ..BaConfig::default()
        },
    };

    let dir = std::env::temp_dir().join(format!("ba_audit_fit_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let frame_path = dir.join("fit.png").to_string_lossy().into_owned();
    let blank_path = dir.join("blank.png").to_string_lossy().into_owned();
    let lit_path = dir.join("lit.png").to_string_lossy().into_owned();

    t.ok(
        "session.reset",
        json!({"width": 64, "height": 36, "samples": 1}),
    );
    t.script(
        r#"const sc = C.scene;
sc.render.engine = 'CYCLES';
sc.cycles.samples = 1;
sc.view_settings.view_transform = 'Standard';
sc.render.film_transparent = true;
sc.world = sc.world || D.worlds.new("World");
sc.world.use_nodes = true;
sc.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0;
for (const o of [...D.objects]) D.objects.remove(o, {do_unlink: true});
const me = D.meshes.new("Cube");
me.from_pydata([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]], [],
               [[0,1,2,3],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]]);
const ob = D.objects.new("Target", me);
ob.location = [5, 5, 0];
sc.collection.objects.link(ob);
const mat = D.materials.new("Glow");
const nt = mat.node_tree;
nt.nodes.clear();
const em = nt.nodes.new("ShaderNodeEmission");
em.inputs["Color"].default_value = [1, 1, 1, 1];
const out = nt.nodes.new("ShaderNodeOutputMaterial");
nt.links.new(em.outputs[0], out.inputs[0]);
me.materials.append(mat);
const cam = D.cameras.new("OrthoCam");
cam.type = 'ORTHO';
cam.ortho_scale = 20;
const camOb = D.objects.new("OrthoCam", cam);
camOb.location = [10, -10, 8];
camOb.rotation_euler = Vector([0, 0, 0]).sub(camOb.location).to_track_quat("-Z", "Y").to_euler();
sc.collection.objects.link(camOb);
sc.camera = camOb;
return true;"#,
    );

    // Direction is kept through the fit: compare the camera's forward vector before and after.
    let forward_before = t.script(
        "return D.objects.get('OrthoCam').matrix_world.to_3x3().matmul(Vector([0, 0, -1]))",
    );
    let loc_before = t.script("return D.objects.get('OrthoCam').location");

    // mode lens on an orthographic camera: centring shifts the camera sideways (default
    // center true) and zooms ortho_scale, keeping the isometric angle.
    let fit = t.ok(
        "camera.fit",
        json!({"objects": ["Target"], "mode": "lens", "fill": 0.5, "apply": true}),
    );
    assert_eq!(fit["mode"], "lens");
    assert_eq!(fit["converged"], true, "{fit}");
    assert!(
        f(&fit["after"]["ortho_scale"]) < f(&fit["before"]["ortho_scale"]),
        "{fit}"
    );
    assert_ne!(fit["after"]["location"], fit["before"]["location"], "{fit}");
    let b = &fit["after"]["bounds"];
    let w = f(&b[2]) - f(&b[0]);
    let h = f(&b[3]) - f(&b[1]);
    close(&json!(w.max(h)), 0.5, 1e-3, "fitted fill share");
    close(&json!((f(&b[0]) + f(&b[2])) * 0.5), 0.5, 1e-3, "centred u");
    close(&json!((f(&b[1]) + f(&b[3])) * 0.5), 0.5, 1e-3, "centred v");

    let forward_after = t.script(
        "return D.objects.get('OrthoCam').matrix_world.to_3x3().matmul(Vector([0, 0, -1]))",
    );
    for axis in 0..3 {
        close(
            &json!(f(&forward_before[axis]) - f(&forward_after[axis])),
            0.0,
            1e-6,
            &format!("forward axis {axis} unchanged"),
        );
    }

    // The projected group is centred and uncropped...
    let p = t.ok("camera.project", json!({"objects": ["Target"]}));
    let pb = &p["objects"][0]["bounds"];
    close(
        &json!((f(&pb[0]) + f(&pb[2])) * 0.5),
        0.5,
        1e-4,
        "projected u",
    );
    close(
        &json!((f(&pb[1]) + f(&pb[3])) * 0.5),
        0.5,
        1e-4,
        "projected v",
    );
    assert_eq!(p["objects"][0]["cropped"], json!([]), "{p}");

    // ...and so is the rendered sprite: its alpha bbox sits around the frame centre, clear of
    // every edge, and the image is not blank.
    let rendered = t.ok(
        "render.frame",
        json!({"path": frame_path, "width": 64, "height": 36, "samples": 1}),
    );
    assert_eq!(rendered["stats"]["is_blank"], false, "{rendered}");
    let bbox = alpha_bbox(&frame_path).expect("the sprite rendered");
    let cu = (bbox[0] + bbox[2]) * 0.5;
    let cv = (bbox[1] + bbox[3]) * 0.5;
    assert!((cu - 0.5).abs() < 0.08, "sprite centre u {cu} in {bbox:?}");
    assert!((cv - 0.5).abs() < 0.08, "sprite centre v {cv} in {bbox:?}");
    assert!(
        bbox[0] > 0.01 && bbox[1] > 0.01 && bbox[2] < 0.99 && bbox[3] < 0.99,
        "the sprite is not cropped: {bbox:?}"
    );

    // An omitted mode on an orthographic camera means lens, not a distance error.
    let auto = t.ok("camera.fit", json!({"objects": ["Target"], "fill": 0.5}));
    assert_eq!(auto["mode"], "lens", "{auto}");

    // center false: no sideways shift, the camera stays exactly where it is.
    t.script(
        r#"const ob = D.objects.get('OrthoCam');
ob.location = [10, -10, 8];
ob.rotation_euler = Vector([0, 0, 0]).sub(ob.location).to_track_quat("-Z", "Y").to_euler();
ob.data.ortho_scale = 20;
D.objects.get('Target').location = [5, 5, 0];
return true;"#,
    );
    let still = t.ok(
        "camera.fit",
        json!({"objects": ["Target"], "mode": "lens", "fill": 0.5, "center": false, "apply": true}),
    );
    assert_eq!(
        still["after"]["location"], still["before"]["location"],
        "{still}"
    );
    close(
        &json!(f(&still["after"]["location"][1])),
        f(&loc_before[1]),
        1e-5,
        "camera unmoved",
    );
    let sb = &still["after"]["bounds"];
    assert!(
        f(&sb[0]) > 1.0 || f(&sb[2]) < 0.0 || f(&sb[1]) > 1.0 || f(&sb[3]) < 0.0,
        "an off-axis group without centring stays out of frame: {still}"
    );

    // --- is_blank on real RGBA frames: a camera pointed away with transparent film is blank;
    // fitted onto the cube it is content.
    t.script(
        r#"const away = D.cameras.new("AwayCam");
away.lens = 50;
const ob = D.objects.new("AwayCam", away);
ob.location = [0, 10, 3];
ob.rotation_euler = Vector([0, 20, 3]).sub(ob.location).to_track_quat("-Z", "Y").to_euler();
C.scene.collection.objects.link(ob);
C.scene.camera = ob;
return true;"#,
    );
    let blank = t.ok(
        "render.frame",
        json!({"path": blank_path, "camera": "AwayCam", "width": 64, "height": 36, "samples": 1}),
    );
    assert_eq!(
        blank["stats"]["is_blank"], true,
        "transparent RGBA: {blank}"
    );
    assert!(alpha_bbox(&blank_path).is_none(), "nothing rendered");
    t.ok(
        "camera.fit",
        json!({"objects": ["Target"], "camera": "AwayCam", "mode": "distance", "apply": true}),
    );
    let lit = t.ok(
        "render.frame",
        json!({"path": lit_path, "camera": "AwayCam", "width": 64, "height": 36, "samples": 1}),
    );
    assert_eq!(
        lit["stats"]["is_blank"], false,
        "a fitted cube is content: {lit}"
    );

    // --- compositor: Image Coordinates / Image Info with unlinked Image warns; constant Mix/AlphaOver does not.
    t.script(
        r#"const group = D.node_groups.new("Comp", "CompositorNodeTree");
group.interface.new_socket("Image", {in_out: "OUTPUT", socket_type: "NodeSocketColor"});
const rl = group.nodes.new("CompositorNodeRLayers");
const over = group.nodes.new("CompositorNodeAlphaOver");
const coords = group.nodes.new("CompositorNodeImageCoordinates");
const info = group.nodes.new("CompositorNodeImageInfo");
const out = group.nodes.new("NodeGroupOutput");
rl.name = "Render Layers";
over.name = "Over";
coords.name = "Coords";
info.name = "Info";
group.links.new(over.outputs[0], out.inputs[0]);
group.links.new(coords.outputs.get("Normalized"), over.inputs[1]);
group.links.new(info.outputs.get("Dimensions"), over.inputs[2]);
C.scene.compositing_node_group = group;
C.scene.render.use_compositing = true;
return [rl.name, coords.name, info.name];"#,
    );
    let issues = t.ok("scene.validate", json!({}))["issues"].clone();
    let flagged: Vec<&serde_json::Value> = issues
        .as_array()
        .unwrap()
        .iter()
        .filter(|issue| issue["code"] == "compositor_unlinked_image_input")
        .collect();
    assert_eq!(
        flagged.len(),
        2,
        "only Coords and Info should warn: {issues}"
    );
    let names: Vec<&str> = flagged
        .iter()
        .filter_map(|i| i["object"].as_str())
        .collect();
    assert!(
        names.contains(&"Coords") && names.contains(&"Info"),
        "{names:?}"
    );
    let c_issue = flagged.iter().find(|i| i["object"] == "Coords").unwrap();
    assert_eq!(c_issue["severity"], "warning", "{c_issue}");
    let message = c_issue["message"].as_str().unwrap();
    assert!(
        message.contains("Comp")
            && message.contains("Coords")
            && message.contains("CompositorNodeImageCoordinates")
            && message.contains("has no Image input linked; outputs are flat constants"),
        "{message}"
    );
    assert!(
        c_issue["fix_hint"]
            .as_str()
            .unwrap()
            .contains("Link Render Layers"),
        "{c_issue}"
    );

    t.script(
        r#"const group = D.node_groups.get("Comp");
const rl = group.nodes.get("Render Layers");
group.links.new(rl.outputs[0], group.nodes.get("Coords").inputs.get("Image"));
group.links.new(rl.outputs[0], group.nodes.get("Info").inputs.get("Image"));
return true;"#,
    );
    let codes = t.validate_codes();
    assert!(
        !codes.contains(&"compositor_unlinked_image_input".to_string()),
        "linked Image input clears the warning (and AlphaOver does not false-positive): {codes:?}"
    );
}
