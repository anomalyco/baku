//! Regression tests covering:
//! 1. Out-of-process RenderExecutor reset on session.open / session.reset / snapshot.restore
//!    and custom attribute (`BAATTR02`) isolation across plain.blend -> veins.blend swaps.
//! 2. Blender 5.3 `ID.users` parity for loaded `.blend` files (including on-disk `id.us == 0`),
//!    newly created datablocks (`D.meshes.new`, `D.objects.new`, etc.), `Object.data` swaps,
//!    and `D.meshes.remove(old)` when `old.users === 0`.
//! 3. `Mesh.attributes.remove(attr)` (by handle and by name), in-place replacement, and
//!    required-attribute protection (`position`).
//! 4. Native USD `MESH_SEQUENCE_CACHE` topology-changing playback with custom point/corner
//!    attributes staged into Cycles `BAATTR02`, plus explicit loud warnings for missing/
//!    unsupported caches and Python `use_module` / `bpy.app.handlers` text blocks.

use crate::support::NativeEngine;
use ba_commands::{
    HandlerRegistry, SessionState,
    render_executor::{self, Outcome, RenderExecutor, Task},
};
use ba_core::dom::Kind;
use ba_protocol::{BaConfig, CommandError};
use ba_spec::SpecRegistry;
use serde_json::{Value, json};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

struct Harness {
    eng: NativeEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    cfg: BaConfig,
}

impl Harness {
    fn new(name: &str) -> Self {
        Self {
            eng: NativeEngine::init_default(false).expect("init_default"),
            handlers: HandlerRegistry::new(),
            specs: SpecRegistry::load_all(),
            state: SessionState::new(name),
            cfg: BaConfig::default(),
        }
    }

    fn ok(&mut self, cmd: &str, params: Value) -> Value {
        self.handlers
            .dispatch(
                cmd,
                &params,
                &mut self.eng,
                &mut self.state,
                &mut self.cfg,
                &self.specs,
            )
            .unwrap_or_else(|e| panic!("{cmd} failed: {e:?}"))
    }

    fn script(&mut self, code: &str) -> Value {
        self.ok("script.run", json!({"code": code}))["result"].clone()
    }
}

fn baattr02_labels(eng: &NativeEngine) -> Vec<(String, Vec<[f32; 4]>)> {
    let snap = eng.snapshot();
    let scene = ba_core::scene::rebuild(&snap).expect("rebuild");
    let mut out = Vec::new();
    for data in scene.assets.0.values() {
        if !data.starts_with(b"BAATTR02") || data.len() < 8 + 32 + 32 + 16 + 4 + 1 {
            continue;
        }
        let mut pos = 8 + 32 + 32 + 16;
        let len = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        let label = String::from_utf8_lossy(&data[pos..pos + len]).into_owned();
        pos += len + 1;
        let mut vals = Vec::new();
        for chunk in data[pos..].as_chunks::<16>().0 {
            vals.push([
                f32::from_le_bytes(chunk[0..4].try_into().unwrap()),
                f32::from_le_bytes(chunk[4..8].try_into().unwrap()),
                f32::from_le_bytes(chunk[8..12].try_into().unwrap()),
                f32::from_le_bytes(chunk[12..16].try_into().unwrap()),
            ]);
        }
        out.push((label, vals));
    }
    out
}

struct RecordingExecutor {
    resets: Arc<AtomicUsize>,
}

impl RenderExecutor for RecordingExecutor {
    fn reset(&mut self) {
        self.resets.fetch_add(1, Ordering::SeqCst);
    }
    fn reserve(&mut self, _config: &BaConfig) -> Result<bool, CommandError> {
        Ok(false)
    }
    fn configure(&mut self, _device: &str) -> Result<(), CommandError> {
        Ok(())
    }
    fn execute(&mut self, _task: Task) -> Result<Outcome, CommandError> {
        Ok(Outcome::Rendered(json!({})))
    }
    fn tick(&mut self) {}
    fn identity(&self) -> Option<Value> {
        None
    }
}

struct ExecutorGuard;
impl Drop for ExecutorGuard {
    fn drop(&mut self) {
        render_executor::install(None);
    }
}

#[test]
fn session_open_reset_and_snapshot_restore_reset_render_executor_and_swap_attributes() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let tmp = tempfile::tempdir().expect("tempdir");
    let plain = tmp.path().join("plain.blend");
    let veins = tmp.path().join("veins.blend");

    let resets = Arc::new(AtomicUsize::new(0));
    render_executor::install(Some(Box::new(RecordingExecutor {
        resets: Arc::clone(&resets),
    })));
    let _guard = ExecutorGuard;

    let mut h = Harness::new("session-open-reset-executor");
    h.ok("session.reset", json!({}));
    assert_eq!(resets.load(Ordering::SeqCst), 1, "session.reset must reset executor");

    h.script(
        r#"
        const me = D.meshes.new("OrganMesh");
        me.from_pydata([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]], [], [[0,1,2,3]]);
        const ob = D.objects.new("Organ", me);
        C.scene.collection.objects.link(ob);
        const mat = D.materials.new("OrganMat");
        mat.use_nodes = true;
        const nt = mat.node_tree;
        const bsdf = nt.nodes.get("Principled BSDF");
        const attr = nt.nodes.new("ShaderNodeAttribute");
        attr.attribute_name = "veins";
        nt.links.new(attr.outputs.get("Fac"), bsdf.inputs.get("Emission Strength"));
        me.materials.append(mat);
        return true;
        "#,
    );
    h.ok("session.save", json!({"path": plain}));

    h.script(
        r#"
        const ob = D.objects.get("Organ");
        const me = ob.data;
        ob.shape_key_add({name: "Basis"});
        const pulse = ob.shape_key_add({name: "Pulse"});
        pulse.value = 0.5;
        const v = me.attributes.new("veins", "FLOAT", "POINT");
        v.data.foreach_set("value", new Float32Array([0.75, 0.75, 0.75, 0.75]));
        return true;
        "#,
    );
    h.ok("session.save", json!({"path": veins}));
    h.ok("snapshot.save", json!({"name": "with_veins"}));

    // Open plain -> snapshot -> open veins in the SAME session.
    let before_open = resets.load(Ordering::SeqCst);
    h.ok("session.open", json!({"path": plain}));
    assert_eq!(
        resets.load(Ordering::SeqCst),
        before_open + 1,
        "session.open plain must reset executor"
    );
    assert!(
        baattr02_labels(&h.eng).is_empty(),
        "plain.blend must have no veins BAATTR02"
    );

    h.ok("session.open", json!({"path": veins}));
    assert_eq!(
        resets.load(Ordering::SeqCst),
        before_open + 2,
        "session.open veins must reset executor"
    );
    let slabs = baattr02_labels(&h.eng);
    assert!(
        slabs
            .iter()
            .any(|(label, vals)| label == ".cycles.attr.veins"
                && vals.len() == 4
                && (vals[0][0] - 0.75).abs() < 1e-5),
        "veins.blend must stage .cycles.attr.veins after opening plain.blend: {slabs:?}"
    );

    // snapshot.restore must also reset the executor.
    let before_restore = resets.load(Ordering::SeqCst);
    h.ok("snapshot.restore", json!({"name": "with_veins"}));
    assert_eq!(
        resets.load(Ordering::SeqCst),
        before_restore + 1,
        "snapshot.restore must reset executor"
    );
}

#[test]
fn mesh_id_us_matches_blender_5_3_table_and_allows_unlinked_remove() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let blend_path = tmp.path().join("loaded_mesh.blend");

    let mut h = Harness::new("id-us-blender53-parity");
    h.ok("session.reset", json!({}));
    h.script(
        r#"
        const me = D.meshes.new("LoadedMesh");
        me.from_pydata([[0,0,0],[1,0,0],[0,1,0]], [], [[0,1,2]]);
        const ob = D.objects.new("Hero", me);
        C.scene.collection.objects.link(ob);
        return true;
        "#,
    );
    h.ok("session.save", json!({"path": blend_path}));

    // Zero out ID.us bytes on disk in the saved .blend, exactly as stock Blender 5.3
    // does during BLO_write_file, to prove Baku recomputes real user counts on open.
    let mut raw = std::fs::read(&blend_path).expect("read blend");
    {
        let parsed = ba_blend::Blend::parse(&raw).expect("parse saved blend");
        let me = parsed
            .ids("ME")
            .find(|v| v.id_name() == "LoadedMesh")
            .expect("LoadedMesh");
        let block = parsed.block(me.old()).expect("ME block");
        let us_field = me.field("id.us").expect("id.us field");
        let off = block.start + us_field.offset();
        raw[off..off + 4].fill(0);
    }
    std::fs::write(&blend_path, &raw).expect("write zeroed us blend");

    h.ok("session.open", json!({"path": blend_path}));
    let rows = h.script(
        r#"
        const o = D.objects.get("Hero");
        const loaded = o.data;
        const row1_loaded = loaded.users;

        const a = D.meshes.new("a");
        const row2_new_a = a.users;

        o.data = a;
        const row3_after_assign_a = a.users;
        const loaded_after_swap = loaded.users;

        // Removing the previously loaded mesh now that its users === 0 must succeed
        // without needing do_unlink, matching stock Blender 5.3.
        if (loaded.users === 0) {
            D.meshes.remove(loaded);
        }
        const loaded_removed = D.meshes.get("LoadedMesh") === null;

        const b = D.meshes.new("b");
        const new_b = b.users;
        o.data = b;
        const row4_a_after_b = a.users;
        const b_after_assign = b.users;

        if (a.users === 0) {
            D.meshes.remove(a);
        }
        const a_removed = D.meshes.get("a") === null;

        // Also check other newly created unlinked datablocks start at 0 (Text at 1 + fake_user).
        const mat = D.materials.new("M0");
        const cam = D.cameras.new("C0");
        const lit = D.lights.new("L0", "POINT");
        const obj_unlinked = D.objects.new("O0", null);
        const txt = D.texts.new("T0");

        return {
            row1_loaded,
            row2_new_a,
            row3_after_assign_a,
            row4_a_after_b,
            loaded_after_swap,
            loaded_removed,
            new_b,
            b_after_assign,
            a_removed,
            other_new: [mat.users, cam.users, lit.users, obj_unlinked.users, txt.users, txt.use_fake_user],
        };
        "#,
    );
    assert_eq!(
        rows,
        json!({
            "row1_loaded": 1,
            "row2_new_a": 0,
            "row3_after_assign_a": 1,
            "row4_a_after_b": 0,
            "loaded_after_swap": 0,
            "loaded_removed": true,
            "new_b": 0,
            "b_after_assign": 1,
            "a_removed": true,
            "other_new": [0, 0, 0, 0, 1, true],
        })
    );
}

#[test]
fn mesh_attributes_remove_supports_inplace_swap_and_protects_required() {
    let mut h = Harness::new("mesh-attributes-remove");
    h.ok("session.reset", json!({}));
    let out = h.script(
        r#"
        const me = D.meshes.new("SwapMesh");
        me.from_pydata([[0,0,0],[1,0,0],[1,1,0],[0,1,0]], [], [[0,1,2,3]]);
        const ob = D.objects.new("SwapObj", me);
        C.scene.collection.objects.link(ob);

        const v1 = me.attributes.new("veins", "FLOAT", "POINT");
        v1.data.foreach_set("value", new Float32Array([0.1, 0.2, 0.3, 0.4]));
        const before = me.attributes.keys();

        // Remove by Attribute object handle, then re-create in-place with a different type/domain.
        me.attributes.remove(v1);
        const after_remove_obj = me.attributes.get("veins");

        const v2 = me.attributes.new("veins", "FLOAT_VECTOR", "POINT");
        v2.data.foreach_set("vector", new Float32Array([1,0,0, 0,1,0, 0,0,1, 1,1,0]));
        const read_vec = new Float32Array(12);
        me.attributes.get("veins").data.foreach_get("vector", read_vec);

        // Remove by string name.
        me.attributes.remove("veins");
        const after_remove_name = me.attributes.get("veins");

        // Removing required built-in 'position' must fail.
        let pos_err = null;
        try {
            me.attributes.remove(me.attributes.get("position"));
        } catch (e) {
            pos_err = e.code || e.message;
        }

        // Removing a non-existent attribute must fail.
        let missing_err = null;
        try {
            me.attributes.remove("does_not_exist");
        } catch (e) {
            missing_err = e.code || e.message;
        }

        return {
            had_veins: before.includes("veins"),
            after_remove_obj,
            v2_type: v2.data_type,
            read_vec_first: [read_vec[0], read_vec[1], read_vec[2]],
            after_remove_name,
            pos_err,
            missing_err,
        };
        "#,
    );
    assert_eq!(out["had_veins"], json!(true));
    assert_eq!(out["after_remove_obj"], Value::Null);
    assert_eq!(out["v2_type"], json!("FLOAT_VECTOR"));
    assert_eq!(out["read_vec_first"], json!([1, 0, 0]));
    assert_eq!(out["after_remove_name"], Value::Null);
    assert!(out["pos_err"].is_string(), "expected error: {out}");
    assert!(out["missing_err"].is_string(), "expected error: {out}");
}

#[test]
fn usd_mesh_sequence_cache_evaluates_topology_changes_and_custom_attributes() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let usd_path = tmp.path().join("sim.usda");
    std::fs::write(
        &usd_path,
        r#"#usda 1.0
(
    upAxis = "Z"
    framesPerSecond = 24
    timeCodesPerSecond = 24
)

def Xform "root"
{
    def Mesh "Sim"
    {
        int[] faceVertexCounts.timeSamples = {
            1: [3],
            2: [4],
        }
        int[] faceVertexIndices.timeSamples = {
            1: [0, 1, 2],
            2: [0, 1, 2, 3],
        }
        point3f[] points.timeSamples = {
            1: [(0, 0, 0), (1, 0, 0), (0, 1, 0)],
            2: [(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)],
        }
        color3f[] primvars:Cd.timeSamples = {
            1: [(1, 0, 0), (1, 0, 0), (1, 0, 0)],
            2: [(0, 0.2, 1), (0, 0.2, 1), (0, 0.2, 1), (0, 0.2, 1)],
        } (
            interpolation = "vertex"
        )
        float[] primvars:vein_glow.timeSamples = {
            1: [0.25, 0.25, 0.25],
            2: [0.85, 0.85, 0.85, 0.85],
        } (
            interpolation = "vertex"
        )
    }
}
"#,
    )
    .expect("write sim.usda");

    let mut h = Harness::new("usd-mesh-seq-cache");
    h.ok("session.reset", json!({}));
    h.script(
        r#"
        const me = D.meshes.new("Placeholder");
        me.from_pydata([[0,0,0],[0.1,0,0],[0,0.1,0]], [], [[0,1,2]]);
        const ob = D.objects.new("SimObj", me);
        C.scene.collection.objects.link(ob);
        const mat = D.materials.new("SimMat");
        mat.use_nodes = true;
        const nt = mat.node_tree;
        const bsdf = nt.nodes.get("Principled BSDF");
        const cd = nt.nodes.new("ShaderNodeAttribute");
        cd.attribute_name = "Cd";
        const glow = nt.nodes.new("ShaderNodeAttribute");
        glow.attribute_name = "vein_glow";
        nt.links.new(cd.outputs.get("Color"), bsdf.inputs.get("Emission Color"));
        nt.links.new(glow.outputs.get("Fac"), bsdf.inputs.get("Emission Strength"));
        me.materials.append(mat);
        return true;
        "#,
    );

    // Attach a CacheFile + MESH_SEQUENCE_CACHE modifier pointing at sim.usda.
    let ob = h.eng.find(Kind::Object, "SimObj").expect("SimObj");
    let cf = h.eng.create(Kind::CacheFile, "sim.usda").expect("CacheFile");
    h.eng
        .set_json(cf, "filepath", json!("//sim.usda"))
        .expect("cf.filepath");
    let mod_h = h
        .eng
        .create_modifier(ob, "MESH_SEQUENCE_CACHE", "UsdCache")
        .expect("modifier");
    h.eng.set_ptr(mod_h, "cache_file", Some(cf)).expect("cache_file");
    h.eng
        .set_json(mod_h, "object_path", json!("/root/Sim"))
        .expect("object_path");

    let blend_path = tmp.path().join("usd_cache_scene.blend");
    h.ok("session.save", json!({"path": blend_path}));
    let opened = h.ok("session.open", json!({"path": blend_path}));
    assert!(
        opened.get("warnings").is_none(),
        "valid USD cache should open without warnings: {opened}"
    );

    // Frame 1: triangle (3 verts, 1 tri), Cd = red, vein_glow = 0.25.
    h.eng.frame_set(1).expect("frame 1");
    let m1 = h.eng.evaluated_mesh_named("SimObj").expect("eval f1");
    assert_eq!(m1.positions.len(), 3, "frame 1 must have 3 vertices");
    assert_eq!(m1.triangles.len(), 1, "frame 1 must have 1 triangle");
    let slabs1 = baattr02_labels(&h.eng);
    assert!(
        slabs1
            .iter()
            .any(|(l, v)| l == ".cycles.attr.vein_glow"
                && v.len() == 3
                && (v[0][0] - 0.25).abs() < 1e-5),
        "frame 1 BAATTR02 missing vein_glow=0.25: {slabs1:?}"
    );
    assert!(
        slabs1
            .iter()
            .any(|(l, v)| l == ".cycles.attr.Cd"
                && v.len() == 3
                && (v[0][0] - 1.0).abs() < 1e-5
                && v[0][2].abs() < 1e-5),
        "frame 1 BAATTR02 missing red Cd: {slabs1:?}"
    );

    // Frame 2: topology changes to a quad (4 verts, 2 tris), Cd = blue, vein_glow = 0.85!
    h.eng.frame_set(2).expect("frame 2");
    let m2 = h.eng.evaluated_mesh_named("SimObj").expect("eval f2");
    assert_eq!(m2.positions.len(), 4, "frame 2 must change topology to 4 vertices");
    assert_eq!(m2.triangles.len(), 2, "frame 2 must change topology to 2 triangles");
    let slabs2 = baattr02_labels(&h.eng);
    assert!(
        slabs2
            .iter()
            .any(|(l, v)| l == ".cycles.attr.vein_glow"
                && v.len() == 4
                && (v[0][0] - 0.85).abs() < 1e-5),
        "frame 2 BAATTR02 missing vein_glow=0.85: {slabs2:?}"
    );
    assert!(
        slabs2
            .iter()
            .any(|(l, v)| l == ".cycles.attr.Cd"
                && v.len() == 4
                && v[0][0].abs() < 1e-5
                && (v[0][2] - 1.0).abs() < 1e-5),
        "frame 2 BAATTR02 missing blue Cd: {slabs2:?}"
    );
}

#[test]
fn unsupported_cache_and_python_handler_emit_loud_warnings_on_open_and_engine() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let blend_path = tmp.path().join("warn_scene.blend");

    let mut h = Harness::new("unsupported-cache-and-python-warnings");
    h.ok("session.reset", json!({}));
    h.script(
        r#"
        const me = D.meshes.new("Base");
        me.from_pydata([[0,0,0],[1,0,0],[0,1,0]], [], [[0,1,2]]);
        const ob = D.objects.new("CachedObj", me);
        C.scene.collection.objects.link(ob);

        const pyHandler = D.texts.new("pulse_handler.py");
        pyHandler.from_string("import bpy\ndef on_frame(scene):\n    pass\nbpy.app.handlers.frame_change_pre.append(on_frame)\n");
        pyHandler.use_module = true;
        return true;
        "#,
    );
    let ob = h.eng.find(Kind::Object, "CachedObj").expect("CachedObj");
    let cf = h
        .eng
        .create(Kind::CacheFile, "missing.abc")
        .expect("CacheFile");
    h.eng
        .set_json(cf, "filepath", json!("//missing.abc"))
        .expect("cf.filepath");
    let mod_h = h
        .eng
        .create_modifier(ob, "MESH_SEQUENCE_CACHE", "BrokenCache")
        .expect("modifier");
    h.eng.set_ptr(mod_h, "cache_file", Some(cf)).expect("cache_file");
    h.eng
        .set_json(mod_h, "object_path", json!("/Sim"))
        .expect("object_path");

    h.ok("session.save", json!({"path": blend_path}));
    let opened = h.ok("session.open", json!({"path": blend_path}));
    let warnings = opened["warnings"]
        .as_array()
        .unwrap_or_else(|| panic!("expected warnings on session.open, got: {opened}"));
    let texts: Vec<&str> = warnings.iter().filter_map(Value::as_str).collect();
    assert!(
        texts
            .iter()
            .any(|w| w.contains("MESH_SEQUENCE_CACHE") && w.contains("missing.abc")),
        "expected missing cache warning, got: {texts:?}"
    );
    assert!(
        texts
            .iter()
            .any(|w| w.contains("pulse_handler.py") && w.contains("bpy.app.handlers")),
        "expected Python handler warning, got: {texts:?}"
    );
    // Lowering warnings on NativeEngine must also carry the cache warning for render commands.
    assert!(
        h.eng
            .warnings()
            .iter()
            .any(|w| w.contains("MESH_SEQUENCE_CACHE") && w.contains("missing.abc")),
        "expected engine warning for render: {:?}",
        h.eng.warnings()
    );
}