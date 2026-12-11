//! script.run hashes the scene from an exact save kept in memory (BlenderEngine::
//! file_save_exact_bytes) instead of a saved file read back: those bytes must be the file's,
//! byte for byte, wherever the copy is placed, so the rollback copy and `changed` stay as they
//! were.
#![cfg(feature = "script")]

use std::path::PathBuf;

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
            .unwrap_or_else(|e| panic!("{code} failed: {e:?}"))
    }

    /// The exact save at `name` in the shm dir, from the file and from memory.
    fn both_saves(&mut self, name: &str) -> (Vec<u8>, Vec<u8>) {
        let path = self.state.shm_dir.join(name);
        std::fs::create_dir_all(&self.state.shm_dir).unwrap();
        self.eng.file_save_exact(&path).expect("file save");
        let file = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let memory = self.eng.file_save_exact_bytes(&path).expect("memory save");
        assert!(!path.exists(), "the memory save wrote {}", path.display());
        (file, memory)
    }
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ba-digest-mem-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Datablocks of many kinds, relative paths, packed and painted images, a linked library with
/// an override and a zero-user mesh.
fn varied_scene(s: &mut Session, dir: &std::path::Path) {
    let lib = dir.join("lib.blend");
    s.run(&format!(
        "const col = D.collections.new('Hero'); C.scene.collection.children.link(col);\n\
         col.objects.link(D.objects.new('HeroOb', D.meshes.new('HeroMesh')));\n\
         await ba.session.save({{path: {lib:?}}});\n\
         await ba.session.reset({{}});\n\
         return null;"
    ));
    s.run(&format!(
        "bpy.ops.mesh.primitive_cube_add(); const cube = C.active_object;\n\
         cube.location = [1, 2, 3]; cube['weight'] = 0.5;\n\
         cube.keyframe_insert('location', {{frame: 4}});\n\
         const ma = D.materials.new('M'); ma.use_nodes = true; cube.data.materials.append(ma);\n\
         const tex = ma.node_tree.nodes.new('ShaderNodeTexImage');\n\
         const t = D.images.new('T', 4, 4); t.source = 'FILE'; t.filepath = '//textures/t.png';\n\
         tex.image = t;\n\
         const g = D.images.new('G', 4, 4);\n\
         g.pixels.foreach_set(new Float32Array(64).map((_, i) => ((i * 37) % 256) / 255));\n\
         const p = D.images.new('P', 4, 4); p.pack();\n\
         C.scene.world = D.worlds.new('W'); C.scene.world.color = [0.1, 0.2, 0.3];\n\
         D.meshes.new('Orphan');\n\
         D.libraries.load({lib:?}, {{collections: ['Hero'], link: true, override: true}});\n\
         return null;"
    ));
}

#[test]
fn an_exact_save_in_memory_is_the_saved_file_byte_for_byte() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "teartest-digest-mem");
        let dir = temp_dir("varied");
        varied_scene(&mut s, &dir);

        // Unsaved: every path is made relative to the copy's place.
        let (file, memory) = s.both_saves("script-digest-after.blend");
        assert!(file.len() > 1000, "{}", file.len());
        assert!(file == memory, "the bytes differ from the file's");

        // Saved elsewhere: relative paths are rebased onto the copy's place.
        let main = dir.join("main.blend");
        s.run(&format!(
            "await ba.session.save({{path: {main:?}}}); return null;"
        ));
        let (file, memory) = s.both_saves("script-prerun.blend");
        assert!(file == memory, "the bytes differ from the file's");
        assert_eq!(
            ba_commands::blend_digest::digest_blend_ids(&memory).unwrap(),
            ba_commands::blend_digest::digest_blend_ids(&file).unwrap()
        );
        let _ = std::fs::remove_dir_all(&dir);
    });
}

#[test]
fn a_rolled_back_run_restores_the_scene_from_the_copy_kept_in_memory() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "teartest-digest-mem-rollback");
        let dir = temp_dir("rollback");
        varied_scene(&mut s, &dir);
        let main = dir.join("main.blend");
        s.run(&format!(
            "await ba.session.save({{path: {main:?}}}); return null;"
        ));
        let probe = "return {objects: Array.from(D.objects).map(o => o.name + (o.library ? '@' : '')).sort(),\n\
                     location: Array.from(D.objects.get('Cube').location), world: Array.from(C.scene.world.color),\n\
                     t: D.images.get('T').filepath, filepath: D.filepath};";
        let before = s.run(probe)["result"].clone();
        let error = s
            .call(
                "script.run",
                json!({"code": "D.objects.get('Cube').location = [9, 9, 9];\n\
                       C.scene.world.color = [1, 1, 1];\n\
                       D.objects.remove(D.objects.get('Cube'));\n\
                       throw new Error('spike');"}),
            )
            .expect_err("the run fails");
        assert_eq!(
            error.details.clone().unwrap_or_default()["rolled_back"],
            true,
            "{error:?}"
        );
        assert_eq!(s.run(probe)["result"], before);
        assert!(
            !s.state.shm_dir.join("script-prerun.blend").exists(),
            "the rollback copy's file is left behind"
        );
        let _ = std::fs::remove_dir_all(&dir);
    });
}
