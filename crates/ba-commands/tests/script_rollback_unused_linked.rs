//! A rollback, and a snapshot restore, give back linked datablocks nothing uses: a linked object
//! never put in a scene, a linked material on nothing. The exact copy kept every unused local
//! datablock but left unused linked ones out, so they were gone after a restore.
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

    /// Every linked datablock: kind, name, library, users and whether it is indirect.
    fn linked(&mut self) -> Value {
        self.run(
            "const out = [];\n\
             for (const kind of ['objects', 'meshes', 'materials']) {\n\
               for (const id of D[kind]) if (id.library) out.push([kind, id.name, id.library.name, id.users, id.is_library_indirect]);\n\
             }\n\
             return {linked: out.sort(), libraries: Array.from(D.libraries).map(l => l.name)};",
        )
    }
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ba-unused-linked-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A library with two mesh objects and a material; the scene links one object into the scene,
/// and links the other object and the material without using them.
fn scene_with_unused_linked(s: &mut Session, lib: &Path) {
    s.run(&format!(
        "for (const name of ['Used', 'Unused']) {{\n\
           const o = D.objects.new(name, D.meshes.new(name + 'Mesh'));\n\
           C.scene.collection.objects.link(o);\n\
         }}\n\
         D.materials.new('LibMat').use_fake_user = true;\n\
         await ba.session.save({{path: {lib:?}}});\n\
         await ba.session.reset({{}});\n\
         const got = D.libraries.load({lib:?}, {{objects: ['Used', 'Unused'], materials: ['LibMat'], link: true}});\n\
         C.scene.collection.objects.link(D.objects.get('Used'));\n\
         return null;"
    ));
}

#[test]
fn a_rolled_back_run_keeps_unused_linked_datablocks() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "teartest-unused-linked");
        let dir = temp_dir("rollback");
        scene_with_unused_linked(&mut s, &dir.join("lib.blend"));
        let before = s.linked();
        let names: Vec<&str> = before["linked"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| e[1].as_str().unwrap())
            .collect();
        assert!(
            names.contains(&"Unused") && names.contains(&"LibMat"),
            "{before}"
        );

        let error = s
            .call(
                "script.run",
                json!({"code": "C.scene.frame_current = 7; throw new Error('spike');"}),
            )
            .expect_err("the run fails");
        assert_eq!(
            error.details.clone().unwrap_or_default()["rolled_back"],
            true,
            "{error:?}"
        );
        assert_eq!(s.linked(), before);
        let _ = std::fs::remove_dir_all(&dir);
    });
}

#[test]
fn a_restored_snapshot_keeps_unused_linked_datablocks() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "teartest-unused-linked-snapshot");
        let dir = temp_dir("snapshot");
        scene_with_unused_linked(&mut s, &dir.join("lib.blend"));
        let before = s.linked();
        s.call("snapshot.save", json!({"name": "pre"}))
            .expect("snapshot.save");
        s.run("C.scene.frame_current = 7; return null;");
        s.call("snapshot.restore", json!({"name": "pre"}))
            .expect("snapshot.restore");
        assert_eq!(s.linked(), before);
        let _ = std::fs::remove_dir_all(&dir);
    });
}
