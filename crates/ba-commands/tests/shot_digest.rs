//! The shot-cache scene digest (blend_digest) changes with everything a render can see and
//! stays put otherwise; isolated shot cameras get their own digest. CPU only, no render.

use ba_commands::blend_digest::{SceneDigest, digest_blend};
use ba_commands::handlers::script;
use ba_commands::{CommandContext, HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::json;

const SCENE: &str = r#"
for (const o of [...D.objects]) D.objects.remove(o, {do_unlink: true});
const me = D.meshes.new("Plane");
me.from_pydata([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], [], [[0, 1, 2, 3]]);
const ob = D.objects.new("Plane", me);
sc.collection.objects.link(ob);
const mat = D.materials.new("Mat");
me.materials.append(mat);
ob.keyframe_insert("location", {frame: 1});
ob.location.x = 2;
ob.keyframe_insert("location", {frame: 10});
// Evaluate frame 1 so the raw property is back at the keyed value, as the save expects.
sc.frame_set(1);
const fc = ob.driver_add("scale", 2);
fc.driver.expression = "1.0";
ob["k"] = 1;
sc.world = sc.world || D.worlds.new("World");
for (const [n, x] of [["CamA", 0], ["CamB", 10], ["CamC", 20]]) {
  const c = D.objects.new(n, D.cameras.new(n));
  sc.collection.objects.link(c);
  c.location = [x, 0, 10];
}
const cb = D.objects.get("CamB");
cb.keyframe_insert("location", {frame: 1});
sc.timeline_markers.new("s1", {frame: 1}).camera = D.objects.get("CamA");
sc.timeline_markers.new("s2", {frame: 10}).camera = cb;
sc.timeline_markers.new("s3", {frame: 20}).camera = D.objects.get("CamC");
sc.camera = D.objects.get("CamA");
sc.frame_start = 1;
sc.frame_end = 30;
"#;

fn cams() -> Vec<String> {
    ["CamA", "CamB", "CamC"].map(String::from).to_vec()
}

fn digest(eng: &mut NativeEngine) -> SceneDigest {
    // Under the cargo state dir (target/test-state), not the temp directory, so the .blend
    // copies these tests save go with target/.
    let dir =
        ba_protocol::platform::state_dir().join(format!("ba-shot-digest-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("scene.blend");
    eng.file_save_exact(&path).expect("save copy");
    let bytes = std::fs::read(&path).unwrap();
    digest_blend(&bytes, &cams()).expect("digest")
}

#[allow(clippy::too_many_arguments)]
fn py(
    eng: &mut NativeEngine,
    state: &mut SessionState,
    cfg: &mut BaConfig,
    specs: &SpecRegistry,
    names: &[String],
    code: &str,
) {
    let mut ctx = CommandContext {
        engine: eng,
        state,
        config: cfg,
        registry: specs,
        registered_commands: names,
    };
    let out = script::handle_run(
        &mut ctx,
        &json!({"code": format!("const sc = C.scene;\n{code}")}),
    )
    .unwrap_or_else(|e| panic!("{code}: {e:?}"));
    assert_eq!(out["truncated"], false, "{code}: {out}");
}

fn local(d: &SceneDigest, cam: &str) -> u64 {
    assert!(d.cameras[cam].isolated, "{cam} should be isolated: {d:?}");
    d.cameras[cam].local
}

#[test]
fn digest_tracks_render_inputs_and_isolates_shot_cameras() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut eng = NativeEngine::init_default(false).expect("ba_init");
    eng.file_reset(64, 36, 1, 24).expect("file_reset");
    let handlers = HandlerRegistry::new();
    let names = handlers.names();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("shot-digest");
    let mut cfg = BaConfig::default();
    macro_rules! py {
        ($code:expr) => {
            py(&mut eng, &mut state, &mut cfg, &specs, &names, $code)
        };
    }
    py!(SCENE);

    // The first save after creating datablocks may still order their IDProperties
    // differently (a one-off cache miss, never a false hit).
    digest(&mut eng);
    let base = digest(&mut eng);
    assert_eq!(base.uncacheable, None);
    assert_eq!(
        digest(&mut eng),
        base,
        "saving twice without edits must not change the digest"
    );
    for cam in ["CamA", "CamB", "CamC"] {
        local(&base, cam);
    }

    // Active camera, markers and the frame number are carried by the shot key, not the
    // digest. (Animated values the current frame wrote back into the scene are part of it.)
    py!(r#"C.scene.camera = D.objects.get("CamC");
C.scene.timeline_markers[1].frame = 12;"#);
    let moved = digest(&mut eng);
    assert_eq!(moved.global, base.global, "camera/marker edits");
    assert_eq!(moved.cameras, base.cameras);
    eng.scene_set_frame(5).unwrap();
    assert_ne!(
        digest(&mut eng).global,
        base.global,
        "animated values at frame 5"
    );
    eng.scene_set_frame(1).unwrap();
    digest(&mut eng);
    assert_eq!(digest(&mut eng), base, "back at frame 1");

    // Editing one isolated camera changes only its own digest.
    let before = digest(&mut eng);
    py!(r#"D.objects.get("CamA").location.z = 11"#);
    let after = digest(&mut eng);
    assert_eq!(after.global, before.global);
    assert_ne!(local(&after, "CamA"), local(&before, "CamA"));
    assert_eq!(local(&after, "CamB"), local(&before, "CamB"));
    py!(r#"D.cameras.get("CamC").lens = 35"#);
    let lens = digest(&mut eng);
    assert_eq!(lens.global, after.global);
    assert_ne!(local(&lens, "CamC"), local(&after, "CamC"));
    // A camera's own action is local to it.
    py!(r#"const cb = D.objects.get("CamB");
cb.location.y = 3;
cb.keyframe_insert("location", {frame: 15});"#);
    let anim = digest(&mut eng);
    assert_eq!(anim.global, lens.global);
    assert_ne!(local(&anim, "CamB"), local(&lens, "CamB"));

    // Everything else a render sees changes the global digest.
    let edits = [
        r#"D.materials.get("Mat").diffuse_color = [1, 0, 0, 1]"#,
        r#"D.materials.get("Mat").use_nodes = true;
D.materials.get("Mat").node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.123"#,
        r#"sc.world.color = [0.2, 0.3, 0.4]"#,
        r#"sc.render.resolution_x = 77"#,
        r#"sc.view_settings.exposure = 0.5"#,
        r#"sc.eevee.taa_render_samples = 3"#,
        r#"const ad = D.objects.get("Plane").animation_data;
ad.action.layers[0].strips[0].channelbag(ad.action_slot).fcurves[0].keyframe_points[1].co.y = 3"#,
        r#"D.objects.get("Plane").animation_data.drivers[0].driver.expression = "1.5""#,
        r#"D.meshes.get("Plane").vertices[0].co.z = 0.25"#,
        r#"D.objects.get("Plane").hide_render = true"#,
        r#"sc.frame_end = 40"#,
        r#"D.objects.get("Plane")["k"] = 2"#,
        r#"const m = D.meshes.get("Plane");
m.use_auto_texspace = false;
m.texspace_location = [1, 2, 3]"#,
    ];
    for edit in edits {
        let before = digest(&mut eng);
        py!(edit);
        let after = digest(&mut eng);
        assert_ne!(after.global, before.global, "edit not detected: {edit}");
        assert_eq!(
            after.cameras, before.cameras,
            "camera digests moved on: {edit}"
        );
    }

    // Anything else pointing at a camera, or a scripted driver naming it, ends its isolation.
    py!(r#"const c = D.objects.new("Child", null);
sc.collection.objects.link(c);
c.parent = D.objects.get("CamA");"#);
    py!(
        r#"const con = D.objects.get("Plane").constraints.new("COPY_LOCATION");
con.target = D.objects.get("CamB");"#
    );
    py!(r#"const fc = D.objects.get("Plane").driver_add("scale", 0);
fc.driver.expression = "bpy.data.objects['CamC'].location.x";"#);
    let shared = digest(&mut eng);
    for cam in ["CamA", "CamB", "CamC"] {
        assert!(
            !shared.cameras[cam].isolated,
            "{cam} should not be isolated"
        );
    }
    // ID properties pointing at a camera (as geometry-node inputs do) count as references.
    py!(r#"const c = D.objects.new("CamE", D.cameras.new("CamE"));
sc.collection.objects.link(c);"#);
    let cam_e = |eng: &mut NativeEngine| {
        digest_blend(&std::fs::read(save(eng)).unwrap(), &["CamE".into()]).unwrap()
    };
    assert!(cam_e(&mut eng).cameras["CamE"].isolated);
    py!(r#"D.objects.get("Plane")["target"] = D.objects.get("CamE")"#);
    assert!(!cam_e(&mut eng).cameras["CamE"].isolated);
    let before = digest(&mut eng);
    py!(r#"D.objects.get("CamA").location.z = 12"#);
    assert_ne!(digest(&mut eng).global, before.global);

    // A camera in an instanced collection is not isolated either.
    py!(r#"const c = D.objects.new("CamD", D.cameras.new("CamD"));
const col = D.collections.new("Rig");
sc.collection.children.link(col);
col.objects.link(c);"#);
    let rig = digest_blend(&std::fs::read(save(&mut eng)).unwrap(), &["CamD".into()]).unwrap();
    assert!(rig.cameras["CamD"].isolated);
    py!(r#"const e = D.objects.new("Inst", null);
sc.collection.objects.link(e);
e.instance_type = "COLLECTION";
e.instance_collection = D.collections.get("Rig");"#);
    let inst = digest_blend(&std::fs::read(save(&mut eng)).unwrap(), &["CamD".into()]).unwrap();
    assert!(!inst.cameras["CamD"].isolated);

    // Physics caches make the scene uncacheable.
    py!(r#"D.objects.get("Plane").modifiers.new("Cloth", "CLOTH")"#);
    assert!(digest(&mut eng).uncacheable.is_some());
}

fn save(eng: &mut NativeEngine) -> std::path::PathBuf {
    let dir = ba_protocol::platform::state_dir();
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("ba-shot-digest-{}-x.blend", std::process::id()));
    eng.file_save_exact(&path).expect("save copy");
    path
}
