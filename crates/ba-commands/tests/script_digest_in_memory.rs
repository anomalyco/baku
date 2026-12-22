//! script.run hashes the scene from an exact save kept in memory (NativeEngine::
//! file_save_exact_bytes) instead of a saved file read back: those bytes must be the file's,
//! byte for byte, wherever the copy is placed, so the rollback copy and `changed` stay as they
//! were.

use std::path::PathBuf;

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
    fn new(eng: &'a mut NativeEngine, name: &str) -> Self {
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
        self.call("script.run", json!({"code": code}))
            .unwrap_or_else(|e| panic!("{code} failed: {e:?}"))
    }

    /// The exact save at `name` in the scratch dir, from the file and from memory.
    fn both_saves(&mut self, name: &str) -> (Vec<u8>, Vec<u8>) {
        let path = self.state.scratch_dir.join(name);
        std::fs::create_dir_all(&self.state.scratch_dir).unwrap();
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
            !s.state.scratch_dir.join("script-prerun.blend").exists(),
            "the rollback copy's file is left behind"
        );
        let _ = std::fs::remove_dir_all(&dir);
    });
}

/// A staged write can read itself and can fail without ever saving, tagging the graph or
/// reloading the file. Block the exact copy's path so a fallback in these runs would fail.
#[test]
fn a_staged_position_commits_or_disappears_without_reopening_the_scene() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "teartest-staged-location");
        s.run(
            r#"
            C.scene.collection.objects.link(D.objects.new('P', null));
            const im = D.images.new('Paint', 2, 2); im.pack();
            im.pixels.foreach_set(new Float32Array(16).fill(0.25));
        "#,
        );
        let probe = "return [D.objects.get('P').location.toArray(), D.images.get('Paint').pixels[0], D.filepath]";
        let before = s.run(probe)["result"].clone();
        let blocked = s.state.scratch_dir.join("script-prerun.blend");
        std::fs::create_dir_all(&blocked).unwrap();
        let dirty = s.state.dirty;
        let err = s
            .call(
                "script.run",
                json!({"code": "const p=D.objects.get('P');p.location.x=2;throw Error('undo');"}),
            )
            .unwrap_err();
        assert!(err.message.contains("undo"));
        assert_eq!(err.details.unwrap()["rolled_back"], true);
        assert_eq!(s.state.dirty, dirty);
        assert_eq!(s.run(probe)["result"], before);

        let target = s.state.scratch_dir.join("oracle.blend");
        let digest = |eng: &NativeEngine| {
            ba_commands::blend_digest::digest_blend_ids(
                &eng.file_save_exact_bytes(&target).unwrap(),
            )
            .unwrap()
        };
        let base = digest(s.eng);
        let result = s.run("const p=D.objects.get('P'); p.location=[1.25,2,3]; return [p.location.x,p.location.toArray()];");
        assert_eq!(result["result"], json!([1.25, [1.25, 2, 3]]));
        let diff = ba_commands::blend_digest::diff_id_digests(&base, &digest(s.eng));
        assert_eq!(diff.categories.len(), 1);
        assert_eq!(diff.category("objects").unwrap().changed, ["P"]);
        assert_eq!(result["changed"]["objects"]["changed_names"], json!(["P"]));
        let noop = s.run("D.objects.get('P').location.x=1.25;");
        assert_eq!(noop["changed"]["objects"]["changed"], 0);

        // The second operation cannot run when the preimage cannot be saved.
        let mixed = "const p=D.objects.get('P');p.location.z=7; C.scene.frame_current=12; throw Error('after both');";
        let e = s.call("script.run", json!({"code":mixed})).unwrap_err();
        assert!(!e.message.contains("after both"));
        std::fs::remove_dir_all(&blocked).unwrap();
        let after = s.run(probe)["result"].clone();
        assert_eq!(after[0], json!([1.25, 2, 3]));
        assert_eq!(after[1], before[1]);
        let e = s.call("script.run", json!({"code":mixed})).unwrap_err();
        assert!(e.message.contains("after both"));
        assert_eq!(e.details.unwrap()["rolled_back"], true);
        assert_eq!(s.run(probe)["result"], after);
        assert_eq!(s.run("return C.scene.frame_current;")["result"], 1);
    });
}

/// Compare the sparse writer with a full save and the two complete canonical hash maps.
/// A renamed referent can change an ID's meaning even if its stored pointer is unchanged.
#[test]
fn incremental_diffs_equal_complete_digests_through_pointer_and_layout_changes() {
    use ba_commands::blend_digest::{diff_id_digests, diff_saved_ids, digest_blend_ids};
    shared_engine(|eng| {
        let mut s = Session::new(eng, "teartest-delta-oracle");
        let dir = temp_dir("delta-oracle");
        varied_scene(&mut s, &dir);
        let path = dir.join("oracle.blend");
        for code in [
            "C.scene.frame_current=6;",
            "D.objects.get('Cube').location.x = 4; C.view_layer.update();",
            "D.materials.get('M').name='NewName';",
            "D.objects.get('Cube')['weight']=2;",
            "D.objects.get('Cube').data.materials.clear();",
            "D.objects.remove(D.objects.get('Cube'));",
            "D.meshes.new('Loose');",
            "await ba.session.reset({});",
        ] {
            let old = s.eng.file_save_exact_bytes(&path).unwrap();
            s.run(code);
            let after = s.eng.file_save_exact_against(&path, &old).unwrap().to_vec();
            let full = s.eng.file_save_exact_bytes(&path).unwrap();
            let a = digest_blend_ids(&old).unwrap();
            let b = digest_blend_ids(&full).unwrap();
            assert_eq!(
                diff_saved_ids(&old, &ba_commands::blend_digest::ExactSave::from(&after[..])).unwrap(),
                diff_id_digests(&a, &b),
                "{code}"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    });
}
