//! scene.inspect's default result is the compact structural overview: counts, the collection
//! tree, cameras, lights, markers, shots, actions, armatures, anchors, materials and custom
//! properties, with each collection's object names capped at 24 and names_omitted counting the
//! rest. detail: true is the row form and adds every row back; the legacy compact flag is gone.
//! GPU-free; one shared engine for both tests.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, CommandError, ErrorCode};
use ba_spec::SpecRegistry;
use blender_sys::{BlenderEngine, shared_engine};
use serde_json::{Value, json};

struct Harness<'a> {
    eng: &'a BlenderEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    cfg: BaConfig,
}

impl<'a> Harness<'a> {
    fn new(eng: &'a BlenderEngine, state: &str) -> Self {
        let mut harness = Self {
            eng,
            handlers: HandlerRegistry::new(),
            specs: SpecRegistry::load_all(),
            state: SessionState::new(state),
            cfg: BaConfig {
                gpu: ba_protocol::GpuMode::Off,
                cycles_device: "CPU".into(),
                ..BaConfig::default()
            },
        };
        harness.ok("session.reset", json!({}));
        harness
    }

    fn call(&mut self, cmd: &str, params: Value) -> Result<Value, CommandError> {
        self.handlers.dispatch(
            cmd,
            &params,
            self.eng,
            &mut self.state,
            &mut self.cfg,
            &self.specs,
        )
    }

    fn ok(&mut self, cmd: &str, params: Value) -> Value {
        self.call(cmd, params.clone())
            .unwrap_or_else(|e| panic!("{cmd} {params} failed: {e:?}"))
    }

    fn err(&mut self, cmd: &str, params: Value) -> CommandError {
        match self.call(cmd, params.clone()) {
            Ok(value) => panic!("{cmd} {params} should have failed, got {value}"),
            Err(error) => error,
        }
    }
}

/// Adds `params.count` cube-mesh objects named E<i> and one material through the bpy binding:
/// scene.inspect reaches them like any other object.
const BUILD: &str = r#"for (let i = 0; i < params.count; i++) {
  const me = D.meshes.new('E' + i + 'Me');
  me.from_pydata([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                  [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], [],
                 [[0, 1, 2, 3], [4, 7, 6, 5], [0, 4, 5, 1], [1, 5, 6, 2],
                  [2, 6, 7, 3], [3, 7, 4, 0]]);
  C.scene.collection.objects.link(D.objects.new('E' + i, me));
}
D.materials.new('Matte');
return D.objects.length;"#;

fn json_bytes(value: &Value) -> usize {
    serde_json::to_vec(value).expect("serialize").len()
}

/// The collection node of that name, anywhere in the tree.
fn node<'a>(nodes: &'a Value, name: &str) -> Option<&'a Value> {
    for item in nodes.as_array()? {
        if item["name"] == name {
            return Some(item);
        }
        if let Some(found) = item.get("children").and_then(|kids| node(kids, name)) {
            return Some(found);
        }
    }
    None
}

#[test]
fn the_overview_is_capped_and_smaller_than_detail() {
    shared_engine(|eng| {
        let mut h = Harness::new(eng, "teartest-step1-compact-inspect");
        let built = h.ok(
            "script.run",
            json!({"code": BUILD, "params": {"count": 106}}),
        );
        assert_eq!(built["result"], json!(106), "{built}");

        let overview = h.ok("scene.inspect", json!({}));
        let detail = h.ok("scene.inspect", json!({"detail": true}));

        // The overview groups; it does not list rows.
        assert!(
            overview.get("objects").is_none(),
            "the overview must not list object rows: {overview}"
        );
        assert_eq!(overview["counts"]["MESH"], json!(106), "{overview}");
        assert_eq!(overview["objects_total"], json!(106), "{overview}");

        // Each collection's names stop at 24, and the overview says how many it left out.
        assert_eq!(overview["names_omitted"], json!(82), "{overview}");
        let master =
            node(&overview["collections"], "Scene Collection").expect("the master collection");
        let names = master["names"]["MESH"]
            .as_array()
            .unwrap_or_else(|| panic!("no MESH names in {master}"));
        assert_eq!(names.len(), 24, "the names cap: {master}");
        assert!(
            names
                .iter()
                .all(|name| name.as_str().is_some_and(|n| n.starts_with('E'))),
            "{master}"
        );

        // It is smaller than the row form and says what it left out.
        let overview_bytes = json_bytes(&overview);
        let detail_bytes = json_bytes(&detail);
        assert!(
            overview_bytes < detail_bytes,
            "the overview returned {overview_bytes} bytes, detail {detail_bytes}"
        );
        assert_eq!(
            overview["more"]["command"],
            json!("scene.inspect"),
            "{overview}"
        );
        assert_eq!(
            overview["more"]["params"],
            json!({"detail": true}),
            "{overview}"
        );

        // detail: true lists every row and the full lists.
        assert_eq!(detail["objects"].as_array().unwrap().len(), 106, "{detail}");
        assert!(detail["materials"].is_array(), "{detail}");
        assert!(detail["collections"].is_array(), "{detail}");

        // The legacy compact flag is gone: the parameter schema refuses it.
        let err = h.err("scene.inspect", json!({"compact": true}));
        assert_eq!(err.code, ErrorCode::ValidationError, "{err:?}");
        assert!(err.message.contains("compact"), "{err:?}");
    });
}

#[test]
fn the_overview_more_call_returns_every_row() {
    shared_engine(|eng| {
        let mut h = Harness::new(eng, "teartest-step1-compact-more");
        let built = h.ok(
            "script.run",
            json!({"code": BUILD, "params": {"count": 104}}),
        );
        assert_eq!(built["result"], json!(104), "{built}");

        let overview = h.ok("scene.inspect", json!({}));
        assert!(overview.get("objects").is_none(), "{overview}");
        assert_eq!(overview["names_omitted"], json!(80), "{overview}");

        // Following the call the overview names returns every row and the lists.
        let followed = h.ok("scene.inspect", overview["more"]["params"].clone());
        assert_eq!(
            followed["objects"].as_array().unwrap().len(),
            104,
            "{followed}"
        );
        assert!(followed["materials"].is_array(), "{followed}");
        assert!(followed["collections"].is_array(), "{followed}");

        // A prefix is the other way to narrow rows: only its objects, nothing else.
        let filtered = h.ok("scene.inspect", json!({"name_prefix": "E1"}));
        let rows = filtered["objects"].as_array().expect("rows");
        assert!(!rows.is_empty(), "{filtered}");
        assert!(
            rows.iter().all(|row| row["name"]
                .as_str()
                .is_some_and(|name| name.starts_with("E1"))),
            "{filtered}"
        );
    });
}
