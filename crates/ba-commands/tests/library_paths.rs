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
use crate::support::{NativeEngine, shared_engine};
use serde_json::{Value, json};

struct Session<'a> {
    eng: &'a mut NativeEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    cfg: BaConfig,
}

impl<'a> Session<'a> {
    fn new(eng: &'a mut NativeEngine) -> Self {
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
    let failed=s.script_err(&format!(
        "D.libraries.load({:?}, {{collections:['Crate'],link:true,override:true}}); throw new Error('discard first import');",lib.to_string_lossy()));
    assert!(
        failed.message.contains("discard first import"),
        "{failed:?}"
    );
    assert!(
        s.state.inputs.paths().next().is_none(),
        "rollback retained a phantom library"
    );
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

fn main_test(eng: &mut NativeEngine) {
    let dir = std::env::temp_dir().join(format!("ba-library-paths-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir");
    let mut s = Session::new(eng);
    library_paths_survive_a_rollback_and_a_restore(&mut s, &dir);
    linking_the_open_file_into_itself_is_refused(&mut s, &dir);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A driver from the rig puts the mesh's keys in the override hierarchy.
/// Exercise Blender's real hierarchy resync (new child) as well as recovery
/// mode, which must open the unsaved exact copy relative to the shot.
#[test]
fn master_resync_keeps_shot_controls_and_exact_copy_origin() {
    shared_engine(|eng| {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().canonicalize().unwrap();
        ba_edit::Project::open(&root)
            .unwrap()
            .init(ba_edit::Timeline::default())
            .unwrap();
        let dir = root.join("shots/s01");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::create_dir(root.join("assets")).unwrap();
        let shot = dir.join("shot.blend");
        let master = root.join("assets/hero.blend");
        let mut s = Session::new(eng);
        s.script(
            r#"
            const c=D.collections.new('Hero'); C.scene.collection.children.link(c);
            const rig=D.objects.new('Rig',null); c.objects.link(rig);
            rig['smile']=0.1; rig.property_overridable_library_set('["smile"]',true);
            const m=D.meshes.new('Face'); m.from_pydata([[0,0,0],[1,0,0],[0,1,0]],[],[[0,1,2]]);
            const face=D.objects.new('Face',m); c.objects.link(face);
            face.shape_key_add({name:'Basis'});
            const k=face.shape_key_add({name:'Smile'}); k.data[1].co=[1,0,.3];
            const d=k.driver_add('value').driver; d.type='AVERAGE';
            const v=d.variables.new(); v.type='SINGLE_PROP'; v.targets[0].id=rig;
            v.targets[0].data_path='["smile"]';
            return true;"#,
        );
        s.ok("session.save", json!({"path":master}));
        s.ok("session.reset", json!({}));
        s.ok("session.save", json!({"path":shot}));
        s.script(r#"
            D.libraries.load('//../../assets/hero.blend',{collections:['Hero'],link:true,override:true});
            const rig=C.scene.objects.get('Rig');
            rig['smile']=.75; rig.keyframe_insert('["smile"]',{frame:1});
            rig['smile']=.25; rig.keyframe_insert('["smile"]',{frame:2});
            return true;"#);
        s.ok("session.save", json!({"path":shot}));
        let bytes = std::fs::read(&shot).unwrap();
        assert!(bytes.len() < 5_000_000);
        let nested = dir.join("versions");
        std::fs::create_dir(&nested).unwrap();
        let saved = s.ok(
            "session.save",
            json!({"path":nested.join("take.blend"),"copy":true}),
        );
        assert!(saved.get("source_warnings").is_none(), "{saved}");
        s.script("C.scene.objects.get('Rig').location=[3,0,0]; return true;");
        ba_commands::render_flush::prepare(s.eng).unwrap();
        let copy = root.join(".render.blend");
        s.eng.file_save_exact(&copy).unwrap();
        s.eng.file_open_copy(&copy).unwrap();
        assert_eq!(
            s.script("return C.scene.objects.get('Rig').location[0];"),
            3
        );
        assert!(
            s.script(LIBRARY_STATE)[0]["filepath"]
                .as_str()
                .unwrap()
                .starts_with("//")
        );
        s.ok("session.open", json!({"path":master}));
        s.script("D.collections.get('Hero').objects.link(D.objects.new('New',null));return true;");
        s.ok("session.save", json!({"path":master}));
        s.ok("session.open", json!({"path":shot}));
        let result = s.script(
            r#"
            const s=C.scene, a=[!!s.objects.get('New')];
            for(const i of [1,2]) {
                s.frame_set(i);
                a.push(s.objects.get('Face').data.shape_keys.key_blocks[1].value);
            }
            return a;"#,
        );
        assert_eq!(result[0], true);
        for (i, value) in [(1, 0.75), (2, 0.25)] {
            assert!(
                (result[i].as_f64().unwrap() - value).abs() < 1e-6,
                "{result}"
            );
        }
        assert_eq!(std::fs::read(&shot).unwrap(), bytes);
        let other = root.join("assets/other.blend");
        std::fs::copy(&master, &other).unwrap();
        s.script("D.libraries[0].filepath='//../../assets/other.blend';return true;");
        for (cmd, params) in [
            ("session.save", json!({"path":shot})),
            (
                "render.frame",
                json!({"device":"CPU","frame":1,"path":root.join("stale.png")}),
            ),
        ] {
            let error = s.call(cmd, params).unwrap_err();
            assert!(error.message.contains("other.blend"), "{error:?}");
        }
        assert_eq!(std::fs::read(&shot).unwrap(), bytes);
        s.ok("session.open", json!({"path":shot}));
        std::fs::remove_file(&master).unwrap();
        let error = s
            .call(
                "render.frame",
                json!({"frame":1,"path":root.join("missing.png")}),
            )
            .unwrap_err();
        assert!(error.message.contains("hero.blend"), "{error:?}");
    });
}
