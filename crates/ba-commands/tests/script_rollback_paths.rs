//! A rollback, and a snapshot restore, give back every path exactly as it was: relative paths
//! of an unsaved scene stay relative (they used to come back absolute, made against the copy's
//! scratch folder), and a saved scene's relative paths and libraries stay as they were.
#![cfg(feature = "script")]

use std::path::{Path, PathBuf};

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
    fn new(eng: &'a BlenderEngine, name: &str) -> Self {
        let mut session = Self {
            eng,
            handlers: HandlerRegistry::new(),
            specs: SpecRegistry::load_all(),
            state: SessionState::new(name),
            cfg: BaConfig::default(),
        };
        session.call("session.reset", json!({})).expect("reset");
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

    fn run(&mut self, code: &str) -> Value {
        self.call("script.run", json!({"code": code, "full_result": true}))
            .unwrap_or_else(|e| panic!("{code} failed: {e:?}"))["result"]
            .clone()
    }

    fn fails(&mut self, code: &str) {
        let error = self
            .call("script.run", json!({"code": code}))
            .expect_err("the run fails");
        assert_eq!(
            error.details.clone().unwrap_or_default()["rolled_back"],
            true,
            "{error:?}"
        );
    }

    /// Every image's and library's path, the file's path and the linked objects.
    fn paths(&mut self) -> Value {
        self.run(
            "const out = {filepath: D.filepath, images: {}, libraries: {}, linked: []};\n\
             for (const im of D.images) out.images[im.name] = im.filepath;\n\
             for (const lib of D.libraries) out.libraries[lib.name] = lib.filepath;\n\
             for (const o of D.objects) if (o.library) out.linked.push(o.name);\n\
             return out;",
        )
    }
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ba-rollback-paths-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A library with an object, saved at `lib`, then a fresh scene that links it and has images
/// with a relative and an absolute path.
fn scene_with_paths(s: &mut Session, lib: &Path, absolute: &Path) {
    s.run(&format!(
        "D.objects.new('LibOb', null); C.scene.collection.objects.link(D.objects.get('LibOb'));\n\
         await ba.session.save({{path: {lib:?}}});\n\
         await ba.session.reset({{}});\n\
         const rel = D.images.new('Rel', 4, 4); rel.source = 'FILE'; rel.filepath = '//textures/t.png';\n\
         const abs = D.images.new('Abs', 4, 4); abs.source = 'FILE'; abs.filepath = {absolute:?};\n\
         const got = D.libraries.load({lib:?}, {{objects: ['LibOb'], link: true}});\n\
         C.scene.collection.objects.link(got.objects[0]);\n\
         return null;"
    ));
}

const FAIL: &str = "D.images.get('Rel').filepath = '//elsewhere.png';\n\
    C.scene.frame_current = 7;\n\
    throw new Error('spike');";

#[test]
fn a_rolled_back_unsaved_scene_keeps_its_relative_paths() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "teartest-paths-unsaved");
        let dir = temp_dir("unsaved");
        scene_with_paths(&mut s, &dir.join("lib.blend"), &dir.join("abs/a.png"));
        let before = s.paths();
        assert_eq!(before["images"]["Rel"], "//textures/t.png", "{before}");
        assert_eq!(before["filepath"], "", "{before}");

        s.fails(FAIL);
        assert_eq!(s.paths(), before);
        let _ = std::fs::remove_dir_all(&dir);
    });
}

#[test]
fn a_rolled_back_saved_scene_keeps_its_paths_and_libraries() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "teartest-paths-saved");
        let dir = temp_dir("saved");
        scene_with_paths(&mut s, &dir.join("lib.blend"), &dir.join("abs/a.png"));
        let main = dir.join("shot/main.blend");
        std::fs::create_dir_all(main.parent().unwrap()).unwrap();
        s.run(&format!(
            "await ba.session.save({{path: {main:?}}}); return null;"
        ));
        let before = s.paths();
        assert_eq!(before["linked"], json!(["LibOb"]), "{before}");

        s.fails(FAIL);
        assert_eq!(s.paths(), before);
        let _ = std::fs::remove_dir_all(&dir);
    });
}

#[test]
fn a_restored_snapshot_of_an_unsaved_scene_keeps_its_relative_paths() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "teartest-paths-snapshot");
        let dir = temp_dir("snapshot");
        scene_with_paths(&mut s, &dir.join("lib.blend"), &dir.join("abs/a.png"));
        let before = s.paths();
        s.call("snapshot.save", json!({"name": "pre"}))
            .expect("snapshot.save");
        s.run("D.images.get('Rel').filepath = '//elsewhere.png'; return null;");
        s.call("snapshot.restore", json!({"name": "pre"}))
            .expect("snapshot.restore");
        assert_eq!(s.paths(), before);
        let _ = std::fs::remove_dir_all(&dir);
    });
}
