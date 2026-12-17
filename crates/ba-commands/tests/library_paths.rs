//! Library paths across the session's own file operations: a rolled-back run and a restored
//! snapshot reopen a copy in the scratch dir, and the relative library paths still name the
//! library from the session's file afterwards (so a save, or make_paths_relative, writes them
//! right); linking the open file into itself is refused with an error instead of taking the
//! daemon down.
//!
//! Blender is initialized once for this binary. No GPU, no render. Run with --test-threads=1.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, CommandError};
use ba_spec::SpecRegistry;
use blender_sys::{BlenderEngine, shared_engine};
use serde_json::{Value, json};

struct Session<'a> {
    eng: &'a BlenderEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    cfg: BaConfig,
}

impl<'a> Session<'a> {
    fn new(eng: &'a BlenderEngine) -> Self {
        let mut session = Self {
            eng,
            handlers: HandlerRegistry::new(),
            specs: SpecRegistry::load_all(),
            state: SessionState::new("teartest-library-paths"),
            cfg: BaConfig::default(),
        };
        session.ok("session.reset", json!({}));
        session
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

    fn script(&mut self, code: &str) -> Value {
        self.ok("script.run", json!({"code": code}))["result"].clone()
    }

    fn script_err(&mut self, code: &str) -> CommandError {
        match self.call("script.run", json!({"code": code})) {
            Ok(value) => panic!("script should have failed, got {value}"),
            Err(error) => error,
        }
    }
}

const LIBRARY_STATE: &str =
    "return [...D.libraries].map((l) => ({filepath: l.filepath, missing: l.is_missing}));";

fn library_paths_survive_a_rollback_and_a_restore(s: &mut Session<'_>, dir: &std::path::Path) {
    let assets = dir.join("assets");
    let shot_dir = dir.join("scenes").join("films").join("shot");
    std::fs::create_dir_all(&assets).unwrap();
    std::fs::create_dir_all(&shot_dir).unwrap();
    let lib = assets.join("crate.blend");
    let shot = shot_dir.join("shot.blend");
    s.ok("session.reset", json!({}));
    s.script(&format!(
        "const c = D.collections.new('Crate');\nC.scene.collection.children.link(c);\nc.objects.link(D.objects.new('CrateEmpty', null));\nawait ba.session.save({{path: {:?}}});\nreturn 1;",
        lib.to_string_lossy()
    ));
    s.ok("session.reset", json!({}));
    s.ok("session.save", json!({"path": shot.to_string_lossy()}));
    s.script(&format!(
        "const got = D.libraries.load({:?}, {{collections: ['Crate'], link: true, relative: true}});\nC.scene.collection.children.link(got.collections[0]);\nawait ba.session.save({{path: D.filepath}});\nreturn 1;",
        lib.to_string_lossy()
    ));
    let saved = s.script(LIBRARY_STATE);
    // Blender keeps the // marker and uses native separators for the relative part.
    let relative = format!(
        "//{}",
        "../../../assets/crate.blend".replace('/', std::path::MAIN_SEPARATOR_STR)
    );
    assert_eq!(saved[0]["filepath"], relative, "{saved}");
    assert_eq!(saved[0]["missing"], false, "{saved}");

    // A failed run reopens the pre-run copy from the scratch dir.
    let error = s.script_err("D.objects.new('Temp', null);\nthrow new Error('probe');");
    assert_eq!(
        error.details.as_ref().unwrap()["rolled_back"],
        true,
        "{error:?}"
    );
    assert_eq!(s.script(LIBRARY_STATE), saved, "after a rollback");

    // A restored snapshot is a copy in the scratch dir too.
    s.ok("snapshot.save", json!({"name": "paths"}));
    s.ok("snapshot.restore", json!({"name": "paths"}));
    assert_eq!(s.script(LIBRARY_STATE), saved, "after snapshot.restore");

    // What the session saves names the library from the saved file.
    s.ok("session.save", json!({"path": shot.to_string_lossy()}));
    s.ok("session.open", json!({"path": shot.to_string_lossy()}));
    assert_eq!(s.script(LIBRARY_STATE), saved, "after save and reopen");
    let paths = s.script(
        "bpy.ops.file.make_paths_relative();\nreturn [...D.libraries].map((l) => l.filepath);",
    );
    assert_eq!(paths, json!([relative]), "make_paths_relative");

    // An unsaved scene's absolute paths stay absolute through a rollback.
    s.ok("session.reset", json!({}));
    s.script(&format!(
        "const got = D.libraries.load({:?}, {{collections: ['Crate'], link: true}});\nC.scene.collection.children.link(got.collections[0]);\nreturn 1;",
        lib.to_string_lossy()
    ));
    let unsaved = s.script(LIBRARY_STATE);
    assert_eq!(
        unsaved[0]["filepath"],
        json!(lib.to_string_lossy()),
        "{unsaved}"
    );
    s.script_err("throw new Error('probe');");
    assert_eq!(
        s.script(LIBRARY_STATE),
        unsaved,
        "unsaved, after a rollback"
    );
}

fn linking_the_open_file_into_itself_is_refused(s: &mut Session<'_>, dir: &std::path::Path) {
    let own = dir.join("own.blend");
    s.ok("session.reset", json!({}));
    s.script(&format!(
        "const c = D.collections.new('Own');\nC.scene.collection.children.link(c);\nawait ba.session.save({{path: {:?}}});\nreturn 1;",
        own.to_string_lossy()
    ));
    for flags in ["link: true", "link: true, override: true", "link: false"] {
        let error = s.script_err(&format!(
            "D.libraries.load(D.filepath, {{collections: ['Own'], {flags}}});"
        ));
        assert!(
            error.message.contains("cannot use current file as library"),
            "{flags}: {error:?}"
        );
        let relative = s.script_err(&format!(
            "D.libraries.load('//own.blend', {{collections: ['Own'], {flags}}});"
        ));
        assert!(
            relative
                .message
                .contains("cannot use current file as library"),
            "{flags} via //: {relative:?}"
        );
    }
    // The session is alive and the scene untouched.
    assert_eq!(
        s.script("return {libraries: D.libraries.length, collections: D.collections.keys()};"),
        json!({"libraries": 0, "collections": ["Own"]})
    );
}

#[test]
fn library_paths_follow_the_session_file() {
    shared_engine(main_test);
}

fn main_test(eng: &BlenderEngine) {
    let dir = std::env::temp_dir().join(format!("ba-library-paths-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir");
    let mut s = Session::new(eng);
    library_paths_survive_a_rollback_and_a_restore(&mut s, &dir);
    linking_the_open_file_into_itself_is_refused(&mut s, &dir);
    let _ = std::fs::remove_dir_all(&dir);
}
