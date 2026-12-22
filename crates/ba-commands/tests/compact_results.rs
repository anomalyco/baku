//! Compact results: commands with a compact form leave out unset fields, defaults, echoes and
//! listings unless asked with detail: true; whatever information they leave out is named in
//! more, with a call that returns it; inside script.run their calls get the full result unless
//! a call passes detail: false. GPU-free.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, CommandError};
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::{Value, json};

struct Harness {
    eng: NativeEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    cfg: BaConfig,
}

impl Harness {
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

    /// The compact and the full result of the same call, each in a fresh copy of the scene, and
    /// what the compact result's more call returns right after it (null without more).
    fn both(&mut self, cmd: &str, params: Value) -> (Value, Value, Value) {
        self.ok("snapshot.save", json!({"name": "before"}));
        let compact = self.ok(cmd, params.clone());
        let followed = match compact.get("more") {
            Some(more) => self.follow(&more.clone()),
            None => Value::Null,
        };
        self.ok("snapshot.restore", json!({"name": "before"}));
        let mut full_params = params;
        full_params["detail"] = json!(true);
        let full = self.ok(cmd, full_params);
        self.ok("snapshot.restore", json!({"name": "before"}));
        (compact, full, followed)
    }

    /// The more hint's call returns what the compact result left out.
    fn follow(&mut self, more: &Value) -> Value {
        let command = more["command"].as_str().expect("more.command");
        self.ok(command, more["params"].clone())
    }
}

fn keys(value: &Value) -> Vec<&str> {
    value
        .as_object()
        .map(|m| m.keys().map(String::as_str).collect())
        .unwrap_or_default()
}

#[test]
fn compact_results_detail_and_more() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut h = Harness {
        eng: NativeEngine::init_default(false).expect("ba_init failed"),
        handlers: HandlerRegistry::new(),
        specs: SpecRegistry::load_all(),
        state: SessionState::new("teartest-compact-results"),
        cfg: BaConfig {
            gpu: ba_protocol::GpuMode::Off,
            cycles_device: "CPU".into(),
            ..BaConfig::default()
        },
    };
    h.ok("session.reset", json!({}));
    h.ok(
        "script.run",
        json!({"code": r#"
const root = D.objects.new("Root", null);
C.scene.collection.objects.link(root);
for (let i = 0; i < 105; i++) {
  const ob = D.objects.new("E" + String(i).padStart(3, "0"), null);
  C.scene.collection.objects.link(ob);
}
const cam = D.objects.new("Cam", D.cameras.new("Cam"));
cam.location = [1, 2, 3];
C.scene.collection.objects.link(cam);
cam.parent = root;
D.materials.new("Base");
return "built";"#}),
    );

    // scene.inspect: the overview groups the scene and names the rows it left out in more; the
    // more call (detail: true) returns the rows and the collections together.
    let (compact, full, followed) = h.both("scene.inspect", json!({}));
    let total = full["objects"].as_array().unwrap().len();
    assert!(
        compact.get("objects").is_none(),
        "the overview must not list object rows: {compact}"
    );
    let more = compact["more"].clone();
    assert!(
        more["omitted"]
            .as_str()
            .unwrap()
            .contains("object's own row"),
        "{more}"
    );
    assert_eq!(followed["objects"].as_array().unwrap().len(), total);
    assert!(followed["collections"].is_array());
    let rows = followed["objects"].as_array().unwrap();
    let cam = rows.iter().find(|r| r["name"] == "Cam").expect("Cam row");
    assert_eq!(cam["parent"], "Root", "{cam}");
    // A row form is compacted too: rows keep only their set fields and the first 100; the
    // rest is counted and named in more.
    let compact_rows = h.ok("scene.inspect", json!({"type_filter": "EMPTY"}));
    let rows = compact_rows["objects"].as_array().unwrap();
    assert_eq!(rows.len(), 100, "{compact_rows}");
    assert_eq!(compact_rows["objects_omitted"], json!(6));
    let row = rows.iter().find(|r| r["name"] == "E000").expect("E000 row");
    assert_eq!(keys(row), vec!["name", "type"], "{row}");
    assert!(compact_rows.get("collections").is_none());
    // A limit is respected without a cap.
    let limited = h.ok("scene.inspect", json!({"limit": 3}));
    assert_eq!(limited["objects"].as_array().unwrap().len(), 3);
    assert!(limited.get("objects_omitted").is_none());

    // render.contact_sheet: the sheet, its cells and what it shows; the rest via more.
    let dir = std::env::temp_dir().join(format!("ba_compact_sheet_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for frame in 1..=2 {
        image::RgbImage::from_pixel(32, 18, image::Rgb([200, 100, 50]))
            .save(dir.join(format!("f_{frame:04}.png")))
            .unwrap();
    }
    let sheet = json!({"images": dir, "path": dir.join("sheet.png")});
    let (compact, full, followed) = h.both("render.contact_sheet", sheet.clone());
    assert!(
        compact["cells"].is_string() && compact["frames"] == json!([1, 2]),
        "{compact}"
    );
    assert!(
        compact.get("tile_width").is_none() && full["tile_width"].is_number(),
        "{compact}"
    );
    assert!(
        followed["tile_width"].is_number() && followed["labels"].is_array(),
        "{followed}"
    );
    // The projection itself only leaves things out (P-CMP-1 for the sheet): run it over the full
    // report and every field it keeps still equals the full one, it invents no field and no null,
    // and it leaves exactly the shape the dispatched compact call returned. cache is the one field
    // it reduces, to the tiles rendered and reused.
    let mut projected = full.clone();
    ba_commands::compact::compact("render.contact_sheet", &sheet, &mut projected);
    assert_eq!(keys(&projected), keys(&compact), "{projected}");
    for key in keys(&projected) {
        assert!(
            key == "more" || key == "cache" || projected[key] == full[key],
            "compaction changed {key}: {} != {}",
            projected[key],
            full[key]
        );
        assert!(
            !projected[key].is_null(),
            "compaction invented a null {key}: {projected}"
        );
    }

    // A rendered sheet (Cycles on the CPU, so this stays GPU-free) reports more than one composed
    // from images: what it rendered with and whether it was this session's first render. Those
    // are left out of the compact form, so the full report and the more call must carry them.
    h.ok(
        "script.run",
        json!({"code": r#"C.scene.camera = D.objects.get("Cam");
C.scene.render.engine = "CYCLES";
C.scene.cycles.device = "CPU";
C.scene.cycles.samples = 1;
return true;"#}),
    );
    let (compact, full, followed) = h.both(
        "render.contact_sheet",
        json!({"frames": [1], "cols": 1, "tile_width": 16, "tile_height": 16,
               "label_position": "none", "path": dir.join("rendered.png")}),
    );
    for key in [
        "preset",
        "engine",
        "first_render_in_session",
        "tile_width",
        "tile_height",
        "labels",
    ] {
        assert!(compact.get(key).is_none(), "compact keeps {key}: {compact}");
        assert!(
            full.get(key).is_some_and(|v| !v.is_null()),
            "detail: true must report {key}: {full}"
        );
        assert!(
            followed.get(key).is_some_and(|v| !v.is_null()),
            "more must return {key}: {followed}"
        );
    }
    assert_eq!(full["preset"], "scene", "{full}");
    assert_eq!(full["engine"], "CYCLES", "{full}");
    // A boolean either way: the compact call above already rendered in this session.
    assert!(full["first_render_in_session"].is_boolean(), "{full}");
    let _ = std::fs::remove_dir_all(&dir);

    // Inside script.run calls get full results, unless a call passes detail: false; that call is
    // the compact overview, so it has no object rows but keeps the grouped collections tree.
    let out = h.ok(
        "script.run",
        json!({"code": "const a = await ba.scene.inspect({}); const b = await ba.scene.inspect({detail: false}); return [a.objects.length, a.collections ? 1 : 0, b.objects === undefined, Array.isArray(b.collections)];"}),
    );
    assert_eq!(out["result"], json!([total, 1, true, true]), "{out}");
}
