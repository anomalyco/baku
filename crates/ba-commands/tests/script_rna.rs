//! script.run's RNA binding (D, C): bpy's layer in JavaScript, on Blender's thread. Properties,
//! collections, RNA functions, bulk arrays, keyframes; removed data raises instead of crashing;
//! file-touching functions and Preferences writes are refused. GPU-free, on the shared engine.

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
            state: SessionState::new("teartest-script-rna"),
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

    /// The program's result.
    fn run(&mut self, code: &str) -> Value {
        self.ok("script.run", json!({"code": code}))["result"].take()
    }
}

#[test]
fn properties_vectors_enums_and_pointers() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let out = s.run(
            r#"
            const me = D.meshes.new("rna_me");
            const ob = D.objects.new("rna_ob", me);
            C.scene.collection.objects.link(ob);
            ob.location = [1, 2, 3];
            ob.location[1] = 5;
            ob.location.z = 7;
            ob.rotation_mode = "XYZ";
            ob.pass_index = 4;
            ob.hide_render = true;
            return {
              loc: ob.location.toArray(), y: ob.location[1], len: ob.location.toArray().length,
              spread: [...ob.scale], mode: ob.rotation_mode, type: ob.type, pass: ob.pass_index,
              hide: ob.hide_render, data: ob.data.name, data_type: String(ob.data), parent: ob.parent,
              scene: C.scene.name, json: JSON.parse(JSON.stringify({l: ob.location})),
            };
            "#,
        );
        // Whole numbers come back as JavaScript numbers do (5, not 5.0).
        assert_eq!(out["loc"], json!([1, 5, 7]), "{out}");
        assert_eq!(out["y"], json!(5));
        assert_eq!(out["len"], json!(3));
        assert_eq!(out["spread"], json!([1, 1, 1]));
        assert_eq!(out["mode"], json!("XYZ"));
        assert_eq!(out["type"], json!("MESH"));
        assert_eq!(out["pass"], json!(4));
        assert_eq!(out["hide"], json!(true));
        assert_eq!(out["data"], json!("rna_me"));
        assert_eq!(out["data_type"], json!("<Mesh>"));
        assert_eq!(out["parent"], Value::Null);
        assert_eq!(out["json"]["l"], json!([1, 5, 7]));
        // The command layer sees what the RNA layer wrote.
        let inspected = s.ok("scene.object_inspect", json!({"name": "rna_ob"}));
        let location: Vec<f64> = inspected["transform"]["location"]
            .as_array()
            .expect("location")
            .iter()
            .filter_map(Value::as_f64)
            .collect();
        assert_eq!(location, [1.0, 5.0, 7.0], "{inspected}");
        assert!(s.state.dirty);
    });
}

#[test]
fn collections_and_functions() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let out = s.run(
            r#"
            const ob = D.objects.new("fn_ob", D.meshes.new("fn_me"));
            C.scene.collection.objects.link(ob);
            const sub = ob.modifiers.new("Sub", "SUBSURF");
            sub.levels = 2;
            const bev = ob.modifiers.new({name: "Bev", type: "BEVEL"});
            const tree = D.node_groups.new("G", "ShaderNodeTree");
            const a = tree.nodes.new("ShaderNodeMath");
            const b = tree.nodes.new("ShaderNodeMath");
            const link = tree.links.new(a.outputs.get(0), b.inputs.get(0));
            const errors = {};
            try { ob.modifiers.new("X"); } catch (e) { errors.missing = e.message; }
            try { ob.modifiers.new("X", "NOPE"); } catch (e) { errors.enum = e.message; }
            try { ob.modifiers.new({name: "X", kind: "BEVEL"}); } catch (e) { errors.keyword = e.message; }
            try { ob.pass_index = "a"; } catch (e) { errors.type = e.message; }
            try { ob.type = "EMPTY"; } catch (e) { errors.readonly = e.message; }
            return {
              mods: ob.modifiers.keys(), n: ob.modifiers.length, first: ob.modifiers.get(0).name,
              by_name: ob.modifiers.get("Bev").type, missing: ob.modifiers.get("nope"),
              last: ob.modifiers.get(-1).name, types: ob.modifiers.map((m) => m.type),
              sub: [String(sub), sub.levels], bev: bev.name, find: ob.modifiers.find("Bev"),
              link: [link.from_node.name, link.to_socket.identifier], nodes: tree.nodes.length,
              errors,
            };
            "#,
        );
        assert_eq!(out["mods"], json!(["Sub", "Bev"]), "{out}");
        assert_eq!(out["n"], json!(2));
        assert_eq!(out["first"], json!("Sub"));
        assert_eq!(out["by_name"], json!("BEVEL"));
        assert_eq!(out["missing"], Value::Null);
        assert_eq!(out["last"], json!("Bev"));
        assert_eq!(out["types"], json!(["SUBSURF", "BEVEL"]));
        assert_eq!(out["sub"], json!(["<SubsurfModifier>", 2]));
        assert_eq!(out["find"], json!(1));
        assert_eq!(out["link"][0], json!("Math"));
        assert_eq!(out["nodes"], json!(2));
        let errors = &out["errors"];
        let has = |key: &str, text: &str| {
            let message = errors[key].as_str().unwrap_or_default();
            assert!(message.contains(text), "{key}: {message}");
        };
        has("missing", "required parameter 'type' missing");
        has("enum", "\"NOPE\" not found");
        has("keyword", "unexpected argument 'kind'");
        has("type", "expected a number");
        has("readonly", "read-only");
    });
}

/// Removed data raises a catchable error through every handle that reached it; nothing crashes.
#[test]
fn removed_data_raises_instead_of_crashing() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let out = s.run(
            r#"
            const ob = D.objects.new("gone", D.meshes.new("gone_me"));
            C.scene.collection.objects.link(ob);
            const again = D.objects.get("gone");
            const mod = ob.modifiers.new("Sub", "SUBSURF");
            const loc = ob.location;
            const master = C.scene.collection;
            const kept = ob.modifiers.new("Keep", "BEVEL");
            ob.modifiers.remove(mod);
            const out = {kept: kept.name};
            const fail = (f) => { try { f(); return "no error"; } catch (e) { return e instanceof Error ? e.message : "not an Error"; } };
            out.mod = fail(() => mod.levels);
            D.objects.remove(ob);
            out.ob = fail(() => ob.name);
            out.again = fail(() => again.location[0]);
            out.loc = fail(() => loc[0]);
            out.kept_after = fail(() => kept.name);
            out.master = master.objects.length >= 0;
            return out;
            "#,
        );
        assert_eq!(out["kept"], json!("Keep"), "{out}");
        assert_eq!(
            out["mod"],
            json!("StructRNA of type SubsurfModifier has been removed")
        );
        assert_eq!(
            out["ob"],
            json!("StructRNA of type Object has been removed")
        );
        assert_eq!(
            out["again"],
            json!("StructRNA of type Object has been removed")
        );
        assert_eq!(
            out["loc"],
            json!("StructRNA of type Object has been removed")
        );
        assert_eq!(
            out["kept_after"],
            json!("StructRNA of type BevelModifier has been removed")
        );
        assert_eq!(out["master"], json!(true));
        // The session keeps serving.
        assert_eq!(s.run("return D.objects.get('gone')"), Value::Null);
    });
}

#[test]
fn foreach_shape_keys_and_keyframes() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let out = s.run(
            r#"
            const me = D.meshes.new("bulk_me");
            me.vertices.add(1000);
            const co = new Float32Array(3000);
            for (let i = 0; i < co.length; i++) co[i] = i * 0.5;
            me.vertices.foreach_set("co", co);
            const back = new Float32Array(3000);
            me.vertices.foreach_get("co", back);
            let wrong = "no error";
            try { me.vertices.foreach_set("co", new Float32Array(5)); } catch (e) { wrong = e.message; }
            const ob = D.objects.new("bulk_ob", me);
            C.scene.collection.objects.link(ob);
            ob.shape_key_add("Basis", false);
            const key = ob.shape_key_add("Up", false);
            for (let i = 2; i < co.length; i += 3) co[i] += 1;
            key.data.foreach_set("co", co);
            const kco = new Float32Array(3000);
            key.data.foreach_get("co", kco);
            for (const f of [1, 11]) { ob.location = [f, 0, 0]; ob.keyframe_insert("location", -1, f); }
            C.scene.frame_set(6, 0);
            return {
              same: back.every((v, i) => v === co[i] || i % 3 === 2), last: back[2999], wrong,
              keys: ob.data.shape_keys.key_blocks.keys(), kz: kco[2], x6: ob.location[0],
            };
            "#,
        );
        assert_eq!(out["same"], json!(true), "{out}");
        assert_eq!(out["last"], json!(1499.5));
        assert!(
            out["wrong"].as_str().unwrap().contains("foreach_set('co')"),
            "{out}"
        );
        assert_eq!(out["keys"], json!(["Basis", "Up"]));
        assert_eq!(out["kz"], json!(2));
        let x6 = out["x6"].as_f64().unwrap();
        assert!(x6 > 1.0 && x6 < 11.0, "{out}");
    });
}

#[test]
fn file_functions_and_preferences_are_refused() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let out = s.run(
            r#"
            const img = D.images.new("img", 4, 4);
            const fail = (f) => { try { f(); return "no error"; } catch (e) { return e.message; } };
            return {
              save: fail(() => img.save()),
              prefs: fail(() => { C.preferences.view.ui_scale = 2; }),
              prefs_read: C.preferences.view.ui_scale > 0,
            };
            "#,
        );
        assert!(
            out["save"].as_str().unwrap().contains("touches files"),
            "{out}"
        );
        assert!(
            out["prefs"].as_str().unwrap().contains("read-only"),
            "{out}"
        );
        assert_eq!(out["prefs_read"], json!(true));
    });
}

/// An uncaught RNA error fails the call at the program's own line.
#[test]
fn uncaught_rna_errors_name_the_program_line() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let err = s
            .call(
                "script.run",
                json!({"code": "const ob = D.objects.new('l', null);\n\nob.modifiers.new('X');"}),
            )
            .expect_err("missing argument");
        assert_eq!(err.code.as_str(), "SCRIPT_ERROR", "{err:?}");
        let details = err.details.as_ref().expect("details");
        assert_eq!(details["line"], json!(3), "{err:?}");
        assert!(err.message.contains("required parameter 'type'"), "{err:?}");
    });
}

/// Imported modules reach D and C like the program.
#[test]
fn modules_see_d_and_c() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let dir = std::env::temp_dir().join(format!("ba-script-rna-mod-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("module dir");
        std::fs::write(
            dir.join("make.js"),
            "export function make(name) {\n  const ob = D.objects.new(name, null);\n  C.scene.collection.objects.link(ob);\n  return ob;\n}\n",
        )
        .expect("module");
        let out = s.ok(
            "script.run",
            json!({
                "code": "import {make} from 'make.js';\nconst ob = make('from_module');\nob.location = [0, 0, 3];\nreturn [ob.name, D.objects.get('from_module').location[2]];",
                "module_paths": [dir.to_string_lossy()],
            }),
        );
        assert_eq!(out["result"], json!(["from_module", 3]), "{out}");
        let _ = std::fs::remove_dir_all(&dir);
    });
}

/// RNA failures are Errors with a code the program can branch on.
#[test]
fn rna_errors_carry_codes() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let out = s.run(
            r#"
            const code = (f) => { try { f(); return "no error"; } catch (e) { return e.code; } };
            const ob = D.objects.new("codes", null);
            const img = D.images.new("codes_img", 4, 4);
            const out = {
              read_only: code(() => { ob.type = "MESH"; }),
              type: code(() => { ob.rotation_mode = "NOPE"; }),
              call: code(() => { C.scene.collection.objects.link(ob); C.scene.collection.objects.link(ob); }),
              denied: code(() => img.save()),
            };
            D.objects.remove(ob);
            out.removed = code(() => ob.name);
            return out;
            "#,
        );
        assert_eq!(
            out,
            json!({"read_only": "RNA_READ_ONLY", "type": "RNA_TYPE", "call": "RNA_CALL", "denied": "RNA_DENIED", "removed": "RNA_REMOVED"})
        );
    });
}

/// Every RNA access runs on Blender's main thread, also after the program computes longer than
/// psychoscript's offload threshold (1 ms): with offload on, such an access would run on the
/// VM's worker thread and fail with RNA_THREAD.
#[test]
fn rna_runs_on_blenders_thread_while_computing() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let out = s.run(
            r#"
            const ob = D.objects.new("busy", null);
            let x = 0;
            for (let k = 0; k < 20; k++) {
              for (let i = 0; i < 100000; i++) x += i % 7;
              ob.pass_index = k;
            }
            return [x > 0, ob.pass_index];
            "#,
        );
        assert_eq!(out, json!([true, 19]));
    });
}

/// bpy's spellings: collections by key and index, globalThis, bpy.data/context/ops as the same objects.
#[test]
fn bpy_spellings_work() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let out = s.run(
            r#"
            for (const name of ["A", "Cube", "Z"]) C.scene.collection.objects.link(D.objects.new(name, D.meshes.new(name)));
            const ob = D.objects["Cube"];
            ob.modifiers.new("Sub", "SUBSURF");
            globalThis.answer = 42;
            const fail = (f) => { try { f(); return "no error"; } catch (e) { return [e.message, e.code]; } };
            return {
              same: [globalThis.D === D, globalThis.C === C, bpy.data === D, bpy.context === C],
              answer, keyed: ob.name, first: D.objects[0].name, last: D.objects[-1].name,
              missing: D.objects["nope"] === undefined, mod: [ob.modifiers[0].name, ob.modifiers["Sub"].levels],
              names: [...D.objects].map((o) => o.name), len: D.objects.length,
              attr: fail(() => { ob.locatoin = 1; }),
              assign: fail(() => { D.objects["x"] = ob; })[0].includes("through their functions"),
            };
            "#,
        );
        assert_eq!(out["same"], json!([true, true, true, true]), "{out}");
        assert_eq!(out["answer"], json!(42));
        assert_eq!(out["keyed"], json!("Cube"));
        assert_eq!(out["first"], json!("A"));
        assert_eq!(out["last"], json!("Z"));
        assert_eq!(out["missing"], json!(true));
        assert_eq!(out["mod"], json!(["Sub", 1]));
        assert_eq!(out["names"], json!(["A", "Cube", "Z"]));
        assert_eq!(out["len"], json!(3));
        assert_eq!(
            out["attr"],
            json!([
                "'Object' object has no attribute 'locatoin' (did you mean 'location'? A new name this close to a property name is refused: it would silently become an ID property)",
                "RNA_TYPE"
            ])
        );
        assert_eq!(out["assign"], json!(true));
    });
}

/// A bpy snippet ported with its spelling kept: data, a modifier, a keyframe and an operator.
#[test]
fn a_ported_bpy_snippet_runs() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let out = s.run(
            r#"
            const mesh = bpy.data.meshes.new("Ported");
            const obj = bpy.data.objects.new("Ported", mesh);
            bpy.context.scene.collection.objects.link(obj);
            obj.modifiers.new("Bevel", "BEVEL");
            obj.location = [0, 0, 2];
            obj.keyframe_insert("location", -1, 1);
            const status = bpy.ops.mesh.primitive_cube_add({size: 1, location: [3, 0, 0]});
            return {
              status, poll: bpy.ops.object.mode_set.poll(), objects: bpy.data.objects.length,
              added: bpy.data.objects["Cube"].location.toArray(), keyed: obj.animation_data !== null,
            };
            "#,
        );
        assert_eq!(out["status"], json!(["FINISHED"]), "{out}");
        assert_eq!(out["poll"], json!(true));
        assert_eq!(out["objects"], json!(2));
        assert_eq!(out["added"], json!([3, 0, 0]));
        assert_eq!(out["keyed"], json!(true));
    });
}

/// Handles stay valid across what bpy's do: other IDs created and removed, mode switches, ba commands,
/// evaluation, arrays growing; only the removal of their own data, or a reset, ends them, with an error.
#[test]
fn handles_survive_other_edits_and_end_only_with_their_data() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let out = s.run(
            r#"
            const me = D.meshes.new("held_me"); me.vertices.add(8);
            const ob = D.objects.new("held", me); C.scene.collection.objects.link(ob);
            const other = D.objects.new("other", null); C.scene.collection.objects.link(other);
            ob.modifiers.new("Sub", "SUBSURF");
            ob.location = [1, 2, 3]; ob.keyframe_insert("location", -1, 1); ob.keyframe_insert("location", -1, 10);
            C.view_layer.objects.active = ob;
            const mod = ob.modifiers.get("Sub"), render = C.scene.render, vert = me.vertices.get(2);
            const fcurve = ob.animation_data.action.layers.get(0).strips.get(0).channelbags.get(0).fcurves.get(0);
            const point = fcurve.keyframe_points.get(0);
            const reads = () => [ob.name, me.name, mod.levels, render.resolution_x > 0, vert.co.length, fcurve.data_path, point.co[0]];
            const steps = [];
            const step = (name) => { try { reads(); steps.push(name); } catch (e) { steps.push(name + ": " + e.message); } };
            for (let i = 0; i < 100; i++) C.scene.collection.objects.link(D.objects.new("n" + i, null));
            step("creations");
            D.objects.remove(other);
            step("removal of another");
            await bpy.ops.object.mode_set({mode: "EDIT"}, {object: ob});
            await bpy.ops.object.mode_set({mode: "OBJECT"}, {object: ob});
            step("mode switch");
            await ba.snapshot.save({name: "handles"});
            step("ba command");
            await ba.scene.inspect({});
            C.evaluated_depsgraph_get();
            step("evaluation");
            me.vertices.add(100);
            ob.keyframe_insert("location", -1, 20);
            step("arrays grow");
            const active = C.view_layer.objects.active.name;
            D.objects.remove(ob);
            let removed;
            try { ob.name; } catch (e) { removed = [e.message, e.code]; }
            return {steps, active, removed, me: me.name};
            "#,
        );
        assert_eq!(
            out["steps"],
            json!([
                "creations",
                "removal of another",
                "mode switch",
                "ba command",
                "evaluation",
                "arrays grow"
            ]),
            "{out}"
        );
        assert_eq!(out["active"], json!("held"));
        assert_eq!(
            out["removed"],
            json!(["StructRNA of type Object has been removed", "RNA_REMOVED"])
        );
        assert_eq!(out["me"], json!("held_me"));
        // A reset replaces every ID: handles kept across it raise.
        let out = s.run(
            r#"
            const ob = D.objects.new("before_reset", null);
            await ba.session.reset({});
            try { return ob.name; } catch (e) { return e.code; }
            "#,
        );
        assert_eq!(out, json!("RNA_REMOVED"));
    });
}

/// Data a function makes or hands back stays reachable: AnimData of an embedded node tree, a Key after its
/// own animation_data_create, an evaluated object across to_mesh and to_mesh_clear.
#[test]
fn function_results_and_evaluated_data_stay_valid() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let out = s.run(
            r#"
            const nt = D.materials.new("M").node_tree;
            nt.nodes.new("ShaderNodeBsdfPrincipled");
            const ad = nt.animation_data_create();
            const before = ad.drivers.find('nodes["Principled BSDF"].inputs[2].default_value', 0);
            const driver = ad.drivers.new('nodes["Principled BSDF"].inputs[2].default_value', 0);
            const me = D.meshes.new("k"); me.vertices.add(3);
            const ob = D.objects.new("K", me); C.scene.collection.objects.link(ob);
            ob.shape_key_add("Basis", false);
            const key = ob.data.shape_keys;
            key.animation_data_create();
            const cube = D.objects.new("E", D.meshes.new("E")); C.scene.collection.objects.link(cube);
            cube.data.vertices.add(8);
            const ev = cube.evaluated_get(C.evaluated_depsgraph_get());
            const temp = ev.to_mesh();
            const n = temp.vertices.length;
            ev.to_mesh_clear();
            let cleared;
            try { temp.vertices.length; } catch (e) { cleared = e.code; }
            return {before, driver: driver.data_path, key: [key.name, key.animation_data !== null], n, cleared, ev: ev.name};
            "#,
        );
        assert_eq!(
            out,
            json!({"before": null, "driver": "nodes[\"Principled BSDF\"].inputs[2].default_value", "key": ["Key", true], "n": 8, "cleared": "RNA_REMOVED", "ev": "E"})
        );
    });
}

/// bpy's struct[key]: ID properties on IDs and pose bones, read and written by subscript, with the mapping
/// methods; null removes one; a near-miss of a property name is refused instead of becoming one.
#[test]
fn id_properties_by_subscript() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let out = s.run(
            r#"
            const ob = D.objects.new("P", null); C.scene.collection.objects.link(ob);
            ob["k"] = 0.5; ob["n"] = 2; ob["s"] = "hi"; ob["v"] = [1, 2.5, 3]; ob["b"] = true; ob["ref"] = D.objects.new("R", null);
            ob["k"] = 1;
            const out = {k: ob["k"], n: ob["n"], s: ob["s"], v: ob["v"], b: ob["b"], ref: ob["ref"].name, missing: ob["nope"] === undefined,
                         keys: ob.keys(), get: ob.get("nope", 7)};
            const fail = (f) => { try { f(); return "no error"; } catch (e) { return [e.name, e.code]; } };
            out.typo = fail(() => { ob.locaton = [1, 2, 3]; });
            out.popped = ob.pop("s");
            ob["n"] = null;
            out.after = ob.keys();
            out.none = ob["n"];
            out.pop_missing = fail(() => ob.pop("gone"));
            out.pop_default = ob.pop("gone", 3);
            const fresh = D.objects.new("F", null);
            out.fresh_pop = fail(() => fresh.pop("x"));
            out.fresh_keys = fresh.keys();
            const rigArm = D.armatures.new("RigArm");
            const rig = D.objects.new("Rig", rigArm);
            C.scene.collection.objects.link(rig);
            C.view_layer.objects.active = rig;
            rig.select_set(true);
            await bpy.ops.object.mode_set({mode: "EDIT"}, {object: rig});
            const root = rigArm.edit_bones.new("root");
            root.head = [0, 0, 0];
            root.tail = [0, 0, 1];
            await bpy.ops.object.mode_set({mode: "OBJECT"}, {object: rig});
            C.view_layer.update();
            const bone = rig.pose.bones["root"];
            bone["ctrl"] = 0.25;
            out.pose = rig.pose.bones[0]["ctrl"];
            return out;
            "#,
        );
        assert_eq!(
            out,
            json!({"k": 1, "n": 2, "s": "hi", "v": [1, 2.5, 3], "b": true, "ref": "R", "missing": true,
                   "keys": ["k", "n", "s", "v", "b", "ref"], "get": 7, "typo": ["TypeError", "RNA_TYPE"],
                   "popped": "hi", "after": ["k", "n", "v", "b", "ref"], "none": null,
                   "pop_missing": ["Error", "RNA_TYPE"], "pop_default": 3,
                   "fresh_pop": ["Error", "RNA_TYPE"], "fresh_keys": [], "pose": 0.25})
        );
    });
}

/// New objects stay valid where Blender reuses the addresses of freed data (evaluated meshes made and cleared
/// in between): IDs are told apart by session_uid, not by address.
#[test]
fn new_ids_at_reused_addresses_are_valid() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let out = s.run(
            r#"
            const out = {made: 0, failed: 0, first: null};
            const ev = (n) => D.objects.get(n).evaluated_get(C.evaluated_depsgraph_get());
            for (let r = 0; r < 40; r++) {
              const names = [];
              for (let i = 0; i < 10; i++) {
                const me = D.meshes.new("m" + r + "_" + i);
                me.vertices.add(3);
                const o = D.objects.new("M" + r + "_" + i, me);
                C.scene.collection.objects.link(o);
                o.modifiers.new("S", "SUBSURF");
                names.push(o.name);
              }
              C.scene.frame_set(1 + (r % 5));
              for (const n of names) { const m = ev(n).to_mesh(); m.vertices.length; ev(n).to_mesh_clear(); }
              for (let i = 0; i < 20; i++) {
                const ob = D.objects.new("E" + r + "_" + i, null);
                C.scene.collection.objects.link(ob);
                try { ob.empty_display_size = 0.2; out.made++; } catch (e) { out.failed++; out.first = out.first || e.message; }
              }
            }
            return out;
            "#,
        );
        assert_eq!(out, json!({"made": 800, "failed": 0, "first": null}));
    });
}

/// Collection members win over item names (an object named "keys" is reached with get), and a program may
/// declare its own D and C without breaking bpy.
#[test]
fn members_win_and_programs_may_shadow_d_and_c() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let out = s.run(
            r#"
            for (const n of ["keys", "find", "mug"]) bpy.context.scene.collection.objects.link(bpy.data.objects.new(n, null));
            const C = 1;
            const D = 2;
            const objects = bpy.data.objects;
            return {
              keys: objects.keys(), find: objects.find("mug"), member: typeof objects["keys"],
              by_get: [objects.get("keys").name, objects.get("find").name], keyed: objects["mug"].name,
              scene: bpy.context.scene.name, shadowed: [C, D],
            };
            "#,
        );
        assert_eq!(
            out,
            json!({"keys": ["find", "keys", "mug"], "find": 2, "member": "function", "by_get": ["keys", "find"],
                   "keyed": "mug", "scene": "Scene", "shadowed": [1, 2]})
        );
    });
}

#[test]
fn non_integer_keys_frozen_prototypes_null_group_delete_and_forged_handles() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let out = s.run(
            r#"
            const cubeMe = D.meshes.new("cube_me");
            cubeMe.from_pydata([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                                [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], [],
                               [[0, 1, 2, 3], [4, 7, 6, 5], [0, 4, 5, 1], [1, 5, 6, 2],
                                [2, 6, 7, 3], [3, 7, 4, 0]]);
            C.scene.collection.objects.link(D.objects.new("Cube", cubeMe));
            const o1 = D.objects.new("1.5", null);
            const o2 = D.objects.new("NaN", null);
            const by_1_5 = D.objects["1.5"]?.name ?? null;
            const by_nan = D.objects["NaN"]?.name ?? null;
            const by_half = D.objects["0.5"]?.name ?? null;
            D.objects.remove(o1);
            D.objects.remove(o2);

            let coll_write_err = null;
            try { D.objects["get"] = 123; } catch (e) { coll_write_err = e.name; }
            let struct_write_err = null;
            try { D.objects["Cube"]["keys"] = 456; } catch (e) { struct_write_err = e.name; }

            // Negative / NaN handles are rejected instead of mapping to handle 0 (BlendData).
            let neg_err = null;
            try { __rna.get(-65536, 0); } catch (e) { neg_err = e.code || e.message; }
            let nan_err = null;
            try { __rna.get(NaN, 0); } catch (e) { nan_err = e.code || e.message; }

            return {
              by_1_5, by_nan, by_half,
              coll_write_err, struct_write_err,
              neg_err, nan_err,
            };
            "#,
        );
        assert_eq!(out["by_1_5"], json!("1.5"), "{out}");
        assert_eq!(out["by_nan"], json!("NaN"), "{out}");
        assert_eq!(out["by_half"], json!(null), "{out}");
        assert_eq!(out["coll_write_err"], json!("TypeError"), "{out}");
        assert_eq!(out["struct_write_err"], json!("TypeError"), "{out}");
        assert_eq!(out["neg_err"], json!("RNA_INVALID"), "{out}");
        assert_eq!(out["nan_err"], json!("RNA_INVALID"), "{out}");
    });
}

#[test]
fn rna_shim_safety_uaf_type_confusion_preferences_files_and_eval_collections() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let out = s.run(
            r#"
            const cubeMe = D.meshes.new("Cube");
            cubeMe.from_pydata([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                                [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], [],
                               [[0, 1, 2, 3], [4, 7, 6, 5], [0, 4, 5, 1], [1, 5, 6, 2],
                                [2, 6, 7, 3], [3, 7, 4, 0]]);
            C.scene.collection.objects.link(D.objects.new("Cube", cubeMe));

            // 1. Same-epoch UAF after Lattice.points_u resize: pt must re-resolve cleanly.
            const lat = D.lattices.new("RevLat");
            const pt = lat.points[0];
            pt.co_deform = [1.25, 2.5, 3.75];
            lat.points_u = 32; lat.points_v = 32; lat.points_w = 16;
            const lat_after = pt.co_deform.toArray();
            const lat_fresh = lat.points[0].co_deform.toArray();
            D.lattices.remove(lat);

            // 2. Same-epoch UAF after ShaderNodeGroup.node_tree = null: sock must raise RNA_REMOVED.
            const grp = D.node_groups.new("RevGrp", "ShaderNodeTree");
            grp.interface.new_socket("MySocket", { in_out: "INPUT", socket_type: "NodeSocketFloat" });
            const mat = D.materials.new("RevMat"); mat.use_nodes = true;
            const gn = mat.node_tree.nodes.new("ShaderNodeGroup");
            gn.node_tree = grp;
            const sock = gn.inputs[0];
            gn.node_tree = null;
            let sock_err = null;
            try { const _ = sock.name; } catch (e) { sock_err = e.code; }
            D.materials.remove(mat);
            D.node_groups.remove(grp);

            // 3. Type confusion on named collection replacement: SUBSURF -> BEVEL raises RNA_REMOVED.
            const cube = D.objects["Cube"];
            const m = cube.modifiers.new("ModX", "SUBSURF");
            cube.modifiers.remove(m);
            const bevel = cube.modifiers.new("ModX", "BEVEL");
            let mod_err = null;
            try { const _ = m.levels; } catch (e) { mod_err = e.code; }
            cube.modifiers.remove(bevel);

            // 4. Collection handles on evaluated / temp IDs survive unrelated epoch bumps.
            const dg = C.evaluated_depsgraph_get();
            const eval_ob = cube.evaluated_get(dg);
            const eval_mods = eval_ob.modifiers;
            const tmp = eval_ob.to_mesh();
            const tmp_verts = tmp.vertices;
            const x = D.objects.new("TmpEpoch", null); D.objects.remove(x);
            const eval_mods_len = eval_mods.length;
            const tmp_verts_len = tmp_verts.length;
            eval_ob.to_mesh_clear();

            // 5. File-touching RNA functions refused with RNA_DENIED.
            let txt_load_err = null;
            try { D.texts.load("/etc/hostname"); } catch (e) { txt_load_err = e.code; }
            let gv_err = null;
            try { C.evaluated_depsgraph_get().debug_relations_graphviz("/tmp/ba-should-not-write.dot"); } catch (e) { gv_err = e.code; }

            // 6. Preferences sub-structs, calls and foreach_set are read-only.
            let theme_err = null;
            try { C.preferences.themes[0].view_3d.space.gradients.high_gradient = [0.5, 0.25, 0.1]; } catch (e) { theme_err = e.code; }
            let pref_call_err = null;
            try { C.preferences.filepaths.asset_libraries.new({ name: "nope", directory: "/tmp" }); } catch (e) { pref_call_err = e.code; }
            let pref_fe_err = null;
            try {
              const repos = C.preferences.extensions.repos;
              repos.foreach_set("enabled", new Uint8Array(repos.length));
            } catch (e) { pref_fe_err = e.code; }

            // 7. Enum flag set accepts [] to clear flags (matching bpy set()).
            C.scene.tool_settings.snap_playhead_element = ["FRAME"];
            C.scene.tool_settings.snap_playhead_element = [];
            const snap_empty = C.scene.tool_settings.snap_playhead_element;

            // 8. Forged huge handle (1e30) gives RNA_INVALID, not BlendData.
            let huge_err = null;
            try { cube.parent = { __h: 1e30 }; } catch (e) { huge_err = e.code; }

            // 9. BlendData foreach_set tags depsgraph so ba.scene.object_inspect sees updated transform.
            const locs = new Float32Array(D.objects.length * 3);
            for (let i = 0; i < D.objects.length; i++) { locs[i * 3] = 7.0; locs[i * 3 + 1] = 8.0; locs[i * 3 + 2] = 9.0; }
            D.objects.foreach_set("location", locs);
            const insp = await ba.scene.object_inspect({ name: "Cube" });

            return {
              lat_same: JSON.stringify(lat_after) === JSON.stringify(lat_fresh),
              sock_err,
              mod_err,
              eval_mods_len,
              tmp_verts_len,
              txt_load_err,
              gv_err,
              theme_err,
              pref_call_err,
              pref_fe_err,
              snap_empty,
              huge_err,
              insp_loc: insp.transform.location,
            };
            "#,
        );
        assert_eq!(out["lat_same"], json!(true), "{out}");
        assert_eq!(out["sock_err"], json!("RNA_REMOVED"), "{out}");
        assert_eq!(out["mod_err"], json!("RNA_REMOVED"), "{out}");
        assert_eq!(out["eval_mods_len"], json!(0), "{out}");
        assert_eq!(out["tmp_verts_len"], json!(8), "{out}");
        assert_eq!(out["txt_load_err"], json!("RNA_DENIED"), "{out}");
        assert_eq!(out["gv_err"], json!("RNA_DENIED"), "{out}");
        assert_eq!(out["theme_err"], json!("RNA_READ_ONLY"), "{out}");
        assert_eq!(out["pref_call_err"], json!("RNA_READ_ONLY"), "{out}");
        assert_eq!(out["pref_fe_err"], json!("RNA_READ_ONLY"), "{out}");
        assert_eq!(out["snap_empty"], json!([]), "{out}");
        assert_eq!(out["huge_err"], json!("RNA_INVALID"), "{out}");
        assert_eq!(out["insp_loc"], json!([7, 8, 9]), "{out}");
    });
}

/// Outputs RNA sizes at call time (dynamic strings and arrays) come back whole: the shim read the
/// length of their ParameterDynAlloc as a pointer, which closed the daemon's socket.
#[test]
fn dynamic_string_and_array_outputs() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let out = s.run(
            r#"
            const t = D.texts.new("DynText");
            t.from_string("hello");
            const me = D.meshes.new("dyn_me");
            me.vertices.add(4);
            const ob = D.objects.new("dyn_ob", me);
            C.scene.collection.objects.link(ob);
            const basis = ob.shape_key_add({name: "Basis"});
            const normals = basis.normals_vertex_get();
            return {
              text: t.as_string(),
              lines: t.lines.length,
              normals_len: normals.length,
              normals_numbers: normals.every((n) => typeof n === "number"),
            };
            "#,
        );
        assert_eq!(out["text"], json!("hello"), "{out}");
        assert_eq!(out["lines"], json!(1), "{out}");
        // 3 floats per vertex, not one scalar read out of the dynamic allocation's header.
        assert_eq!(out["normals_len"], json!(12), "{out}");
        assert_eq!(out["normals_numbers"], json!(true), "{out}");
    });
}

/// Dynamic array parameters take a sequence of any length, as bpy's: VertexGroup.add and remove
/// a list of indices (or an Int32Array), normals_split_custom_set rows of three floats.
#[test]
fn dynamic_array_parameters() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let out = s.run(
            r#"
            bpy.ops.mesh.primitive_cube_add();
            const ob = C.object;
            const me = ob.data;
            const vg = ob.vertex_groups.new({name: "dyn"});
            vg.add([0, 1, 2], 0.5, "REPLACE");
            vg.add(new Int32Array([3]), 0.25, "REPLACE");
            vg.add([], 1.0, "REPLACE");
            vg.remove([1]);
            const weights = [0, 1, 2, 3, 4].map((i) => {
              const g = me.vertices[i].groups;
              return g.length ? g[0].weight : null;
            });
            const errors = {};
            try { vg.add(0, 1.0, "REPLACE"); } catch (e) { errors.number = e.code; }
            me.normals_split_custom_set(Array.from({length: me.loops.length}, () => [0, 0, 1]));
            const round = (v) => [v.x, v.y, v.z].map((n) => Math.round(n * 1000) / 1000);
            const up = round(me.corner_normals[0].vector);
            me.normals_split_custom_set_from_vertices(Array.from({length: me.vertices.length}, () => [1, 0, 0]));
            const side = round(me.corner_normals[0].vector);
            try { me.normals_split_custom_set([[0, 1]]); } catch (e) { errors.row = e.code; }
            return {weights, up, side, errors};
            "#,
        );
        assert_eq!(out["weights"], json!([0.5, null, 0.5, 0.25, null]), "{out}");
        assert_eq!(out["up"], json!([0, 0, 1]), "{out}");
        assert_eq!(out["side"], json!([1, 0, 0]), "{out}");
        assert_eq!(
            out["errors"],
            json!({"number": "RNA_TYPE", "row": "RNA_TYPE"}),
            "{out}"
        );
    });
}
/// An ID property holds a bare ID pointer, so only data-blocks of this file can be stored: an
/// evaluated copy or a to_mesh() result would dangle as soon as its owner dropped it.
#[test]
fn id_properties_refuse_evaluated_and_temporary_ids() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let out = s.run(
            r#"
            const me = D.meshes.new("idp_me");
            me.vertices.add(3);
            const cube = D.objects.new("idp_ob", me);
            C.scene.collection.objects.link(cube);
            const fail = (f) => { try { f(); return "no error"; } catch (e) { return [e.code, e.message]; } };
            const dg = C.evaluated_depsgraph_get();
            const ev = cube.evaluated_get(dg);
            const tmp = ev.to_mesh();
            const temp_mesh = fail(() => { cube["bad"] = tmp; });
            const evaluated = fail(() => { cube["also"] = ev; });
            ev.to_mesh_clear();
            cube["ok"] = me;
            return {
              temp_mesh_code: temp_mesh[0], temp_mesh_msg: temp_mesh[1],
              evaluated_code: evaluated[0],
              keys: cube.keys(), stored: cube["ok"].name, dangling: cube["bad"] === undefined,
            };
            "#,
        );
        assert_eq!(out["temp_mesh_code"], json!("RNA_TYPE"), "{out}");
        assert!(
            out["temp_mesh_msg"]
                .as_str()
                .unwrap_or_default()
                .contains("temporary"),
            "{out}"
        );
        assert_eq!(out["evaluated_code"], json!("RNA_TYPE"), "{out}");
        assert_eq!(out["keys"], json!(["ok"]), "{out}");
        assert_eq!(out["stored"], json!("idp_me"), "{out}");
        assert_eq!(out["dangling"], json!(true), "{out}");
    });
}
/// C.evaluated_depsgraph_get() is the view layer's depsgraph, which bpy keeps using across calls: the
/// handle it returned died at the next RNA function call ("StructRNA of type Depsgraph may have moved
/// since the last RNA function call"), so the second scene.ray_cast(dg, ...) threw.
#[test]
fn function_returned_depsgraph_outlives_later_calls() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let out = s.run(
            r#"
            const me = D.meshes.new("dg_me");
            me.from_pydata([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], [], [[0, 1, 2, 3]]);
            C.scene.collection.objects.link(D.objects.new("dg_plane", me));
            const dg = C.evaluated_depsgraph_get();
            const first = C.scene.ray_cast(dg, [0, 0, 5], [0, 0, -1]);
            const second = C.scene.ray_cast(dg, [0.5, 0.5, 5], [0, 0, -1]);
            const vl = dg.view_layer;
            C.view_layer.update();
            const ev = D.objects.get("dg_plane").evaluated_get(dg);
            return {
              hits: [first[0], second[0], second[4].name],
              view_layer: vl.name === C.view_layer.name,
              after_update: dg.scene.name === C.scene.name,
              evaluated: ev.name,
            };
            "#,
        );
        assert_eq!(out["hits"], json!([true, true, "dg_plane"]), "{out}");
        assert_eq!(out["view_layer"], json!(true), "{out}");
        assert_eq!(out["after_update"], json!(true), "{out}");
        assert_eq!(out["evaluated"], json!("dg_plane"), "{out}");
    });
}

/// Pointer properties whose struct is registered at runtime (an add-on's PropertyGroup: every Cycles
/// settings group) resolve like any other struct. Blender gives such a struct its own editable `name`
/// over the read-only one it inherits from PropertyGroup, so the type's property table listed `name`
/// twice and the binding defined that accessor twice: "TypeError: Cannot redefine property: name"
/// at the access, for Scene/Object/Mesh/Material/Light/Camera/World/ViewLayer alike.
#[test]
fn runtime_registered_structs_resolve_like_any_other() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let out = s.run(
            r#"
            const pgMe = D.meshes.new("PgCubeMe");
            pgMe.from_pydata([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                              [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], [],
                             [[0, 1, 2, 3], [4, 7, 6, 5], [0, 4, 5, 1], [1, 5, 6, 2],
                              [2, 6, 7, 3], [3, 7, 4, 0]]);
            C.scene.collection.objects.link(D.objects.new("PgCube", pgMe));
            const ob = D.objects["PgCube"];
            if (C.scene.world === null) { C.scene.world = D.worlds.new("PgWorld"); }
            const world = C.scene.world;

            // An enum and an int of a runtime-registered group read and write.
            const device_before = C.scene.cycles.device;
            C.scene.cycles.device = "GPU";
            const device = C.scene.cycles.device;
            C.scene.cycles.device = device_before;
            const samples_before = C.scene.cycles.samples;
            C.scene.cycles.samples = 77;
            const samples = C.scene.cycles.samples;

            // name is the struct's own RNA name property (PropertyGroup has one), not a member's.
            const name_type = typeof C.scene.cycles.name;
            C.scene.cycles.name = "pg";
            const name = C.scene.cycles.name;

            // Every group that threw, and each type listing every property once.
            const groups = {};
            const dupes = {};
            const probe = (label, o) => {
              groups[label] = String(o);
              const names = JSON.parse(__rna.type(o.__h % 65536)).props.map((d) => d[0]);
              const twice = names.filter((n, i) => names.indexOf(n) !== i);
              if (twice.length > 0) { dupes[label] = twice; }
            };
            probe("scene", C.scene.cycles);
            probe("scene_curves", C.scene.cycles_curves);
            probe("object", ob.cycles);
            probe("mesh", ob.data.cycles);
            probe("material", D.materials.new("PgMat").cycles);
            probe("light", D.lights.new("PgLight", "POINT").cycles);
            probe("camera", D.cameras.new("PgCam").cycles_custom);
            probe("world", world.cycles);
            probe("world_visibility", world.cycles_visibility);
            probe("view_layer", C.view_layer.cycles);

            // A collection of runtime-registered structs iterates, and its items' name is their
            // RNA name, which is what the collection keys them by.
            const devices = C.preferences.addons.get("cycles").preferences.devices;
            const device_names = devices.map((d) => d.name);
            return {
              device, samples, samples_was_number: typeof samples_before === "number",
              name, name_type, groups, dupes,
              devices_len: devices.length, devices_iterated: [...devices].length,
              device_names, device_keys: devices.keys(),
              device_names_are_strings: device_names.every((n) => typeof n === "string" && n.length > 0),
            };
            "#,
        );
        assert_eq!(out["device"], json!("GPU"), "{out}");
        assert_eq!(out["samples"], json!(77), "{out}");
        assert_eq!(out["samples_was_number"], json!(true), "{out}");
        assert_eq!(out["name"], json!("pg"), "{out}");
        assert_eq!(out["name_type"], json!("string"), "{out}");
        // No property of these types is listed (and so defined) twice.
        assert_eq!(out["dupes"], json!({}), "{out}");
        let groups = out["groups"].as_object().expect("groups");
        assert_eq!(groups.len(), 10, "{out}");
        assert_eq!(groups["scene"], json!("<CyclesRenderSettings>"), "{out}");
        assert_eq!(groups["object"], json!("<CyclesObjectSettings>"), "{out}");
        for (label, shown) in groups {
            let shown = shown.as_str().unwrap_or_default();
            assert!(
                shown.starts_with('<') && shown.ends_with('>') && shown.len() > 2,
                "{label} resolved to {shown}: {out}"
            );
        }
        // The device list is this machine's (it may be empty); whatever is in it resolves.
        assert_eq!(out["devices_iterated"], out["devices_len"], "{out}");
        assert_eq!(out["device_names"], out["device_keys"], "{out}");
        assert_eq!(out["device_names_are_strings"], json!(true), "{out}");
    });
}

/// Mesh.shade_smooth and Mesh.shade_flat write the same use_smooth flag every polygon has,
/// as _bpy_types.py does, so a converted glTF mesh is smooth in one call.
#[test]
fn mesh_shade_smooth_and_flat_set_every_polygon() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let out = s.run(
            r#"
            const me = D.meshes.new("smooth_me");
            me.from_pydata([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], [], [[0, 1, 2], [1, 3, 2]]);
            const ob = D.objects.new("smooth_ob", me);
            C.scene.collection.objects.link(ob);
            me.shade_smooth();
            const smooth = me.polygons.map((p) => p.use_smooth);
            me.shade_flat();
            const flat = me.polygons.map((p) => p.use_smooth);
            return {count: me.polygons.length, smooth, flat,
                    smoothAll: smooth.every((v) => v === true), flatAll: flat.every((v) => v === false)};
            "#,
        );
        assert_eq!(out["count"], json!(2), "{out}");
        assert_eq!(out["smooth"], json!([true, true]), "{out}");
        assert_eq!(out["flat"], json!([false, false]), "{out}");
        assert_eq!(out["smoothAll"], json!(true), "{out}");
        assert_eq!(out["flatAll"], json!(true), "{out}");
    });
}

/// Object.users_collection lists the collections holding the object (bpy.data.collections
/// first, then each scene's master collection) as a plain array, so it spreads and iterates;
/// unlinking through it moves an object between collections without a stale handle.
#[test]
fn object_users_collection_spreads_and_moves_between_collections() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let out = s.run(
            r#"
            const ob = D.objects.new("uc_ob", null);
            C.scene.collection.objects.link(ob);
            const from = [ob.users_collection.map((c) => c.name)];
            const a = D.collections.new("UCA");
            const b = D.collections.new("UCB");
            C.scene.collection.children.link(a);
            C.scene.collection.children.link(b);
            a.objects.link(ob);
            C.scene.collection.objects.unlink(ob);
            const inA = [...ob.users_collection].map((c) => c.name).sort();
            const array = Array.isArray(ob.users_collection);
            for (const c of ob.users_collection) { c.objects.unlink(ob); }
            const emptied = ob.users_collection.length;
            b.objects.link(ob);
            const inB = ob.users_collection.map((c) => c.name);
            return {from, inA, array, emptied, inB, linkedInB: b.objects.get("uc_ob") !== null};
            "#,
        );
        assert_eq!(out["array"], json!(true), "{out}");
        assert_eq!(out["from"], json!([["Scene Collection"]]), "{out}");
        assert_eq!(out["inA"], json!(["UCA"]), "{out}");
        assert_eq!(out["emptied"], json!(0), "{out}");
        assert_eq!(out["inB"], json!(["UCB"]), "{out}");
        assert_eq!(out["linkedInB"], json!(true), "{out}");
    });
}

/// Every bpy collection this binding builds (objects, drivers, F-curves, modifiers, layers,
/// slots, node sockets) iterates with Symbol.iterator, so [coll] spreads into a plain array.
#[test]
fn bpy_collections_spread_into_arrays() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let out = s.run(
            r#"
            const ob = D.objects.new("spread_ob", null);
            C.scene.collection.objects.link(ob);
            ob.keyframe_insert("location", 0, 1);
            const act = ob.animation_data.action;
            const cb = act.layers.get(0).strips.get(0).channelbags.get(0);
            const fcu = cb.fcurves.get(0);
            fcu.modifiers.new("NOISE");
            const tree = D.node_groups.new("spread_nodes", "ShaderNodeTree");
            const node = tree.nodes.new("ShaderNodeMath");
            return {
              drivers: [...ob.animation_data.drivers].length,
              fcurves: [...cb.fcurves].length,
              modifiers: [...fcu.modifiers].length,
              layers: [...act.layers].length,
              slots: [...act.slots].length,
              inputsMatch: [...node.inputs].length === node.inputs.length && node.inputs.length > 0,
              outputsMatch: [...node.outputs].length === node.outputs.length && node.outputs.length > 0,
              each: [...cb.fcurves].every((c) => c.data_path !== ""),
            };
            "#,
        );
        assert_eq!(out["drivers"], json!(0), "{out}");
        assert_eq!(out["fcurves"], json!(1), "{out}");
        assert_eq!(out["modifiers"], json!(1), "{out}");
        assert_eq!(out["layers"], json!(1), "{out}");
        assert!(out["slots"].as_i64().unwrap_or(0) >= 1, "{out}");
        assert_eq!(out["inputsMatch"], json!(true), "{out}");
        assert_eq!(out["outputsMatch"], json!(true), "{out}");
        assert_eq!(out["each"], json!(true), "{out}");
    });
}

/// An RNA collection's own find(data_path) keeps winning; a function there is a clear
/// TypeError that names the array form, and collections without an RNA find keep JS find.
#[test]
fn collection_find_with_a_function_names_the_array_form() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let out = s.run(
            r#"
            const me = D.meshes.new("find_me");
            const ob = D.objects.new("find_ob", me);
            C.scene.collection.objects.link(ob);
            ob.location = [0, 0, 0];
            ob.keyframe_insert("location", 0, 1);
            const fcs = ob.animation_data.action.layers.get(0).strips.get(0).channelbags.get(0).fcurves;
            let message = null;
            let code = null;
            try { fcs.find((c) => c.data_path === "location"); } catch (e) { message = e.message; code = e.code; }
            const byPath = fcs.find("location", {index: 0});
            const byArray = [...fcs].find((c) => c.data_path === "location");
            const tree = D.node_groups.new("find_nodes", "ShaderNodeTree");
            const node = tree.nodes.new("ShaderNodeMath");
            return {
              message, code,
              hit: byPath === null ? null : [byPath.data_path, byPath.array_index],
              array: byArray === null ? null : byArray.data_path,
              nodes: (tree.nodes.find((n) => n.name === node.name) || {}).name || null,
            };
            "#,
        );
        let message = out["message"].as_str().unwrap_or_else(|| panic!("{out}"));
        assert!(
            message.contains(".find() takes a name or data_path")
                && message.contains("[...coll].find(fn)"),
            "message: {out}"
        );
        assert_eq!(out["code"], json!("RNA_TYPE"), "{out}");
        assert_eq!(out["hit"], json!(["location", 0]), "{out}");
        assert_eq!(out["array"], json!("location"), "{out}");
        assert_eq!(out["nodes"], json!("Math"), "{out}");
    });
}

/// bpy's del ob['k']: delete removes an ID property by subscript or by name; a missing key raises pop's
/// KeyError and changes nothing; del of a collection item is a TypeError, as in bpy; a failed run rolls a
/// delete back.
#[test]
fn delete_removes_id_properties_as_bpy_del_does() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        s.run(
            r#"
            const ob = D.objects.new("Del", null); C.scene.collection.objects.link(ob);
            ob["k"] = 1; ob["j"] = 2; ob["kept"] = 3;
            "#,
        );
        let out = s.run(
            r#"
            const ob = D.objects.get("Del");
            const fail = (f) => { try { f(); return "no error"; } catch (e) { return [e.name, e.code, e.message]; } };
            const deleted = [delete ob["k"], delete ob.j];
            const after = ob.keys();
            const missing = fail(() => { delete ob["gone"]; });
            const missing_dot = fail(() => { delete ob.gone; });
            const unchanged = ob.keys();
            const coll = fail(() => { delete D.objects["Del"]; });
            return {deleted, after, missing, missing_dot, unchanged, coll: [coll[0], coll[1]], still: D.objects.get("Del") !== null};
            "#,
        );
        assert_eq!(
            out,
            json!({"deleted": [true, true], "after": ["kept"],
                   "missing": ["Error", "RNA_TYPE", "KeyError: 'gone'"],
                   "missing_dot": ["Error", "RNA_TYPE", "KeyError: 'gone'"],
                   "unchanged": ["kept"], "coll": ["TypeError", "RNA_TYPE"], "still": true})
        );
        let err = s
            .call(
                "script.run",
                json!({"code": "delete D.objects.get('Del')['kept'];\nthrow new Error('after the delete');"}),
            )
            .expect_err("the run throws");
        assert_eq!(
            err.details.as_ref().unwrap()["rolled_back"],
            json!(true),
            "{err:?}"
        );
        let out = s.run("return D.objects.get('Del').keys();");
        assert_eq!(out, json!(["kept"]));
    });
}

/// The near-name guard is for ob.name = v: ob['name'] = v sets the ID property, as in bpy. A refused write
/// fails at the program's line, with no frame of the binding in its stack.
#[test]
fn near_names_are_refused_for_dot_access_only() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let out = s.run(
            r#"
            const ob = D.objects.new("Guard", null);
            const fail = (f) => { try { f(); return "no error"; } catch (e) { return [e.name, e.code]; } };
            const dot = fail(() => { ob.nmae = 1; });
            ob["nmae"] = 1;
            const key = "locaton";
            ob[key] = 2;
            return {dot, keys: ob.keys(), stored: [ob["nmae"], ob.locaton], name: ob.name};
            "#,
        );
        assert_eq!(
            out,
            json!({"dot": ["TypeError", "RNA_TYPE"], "keys": ["nmae", "locaton"], "stored": [1, 2], "name": "Guard"})
        );
        let err = s
            .call(
                "script.run",
                json!({"code": "const x = 1;\n\nD.objects.new('Guard2', null).nmae = x;"}),
            )
            .expect_err("refused");
        let details = err.details.as_ref().unwrap();
        assert_eq!(details["line"], json!(3), "{err:?}");
        assert_eq!(details["file"], json!("<program>"), "{err:?}");
        assert!(err.message.starts_with("<program>:3:"), "{err:?}");
        let stack = details["stack"].as_array().cloned().unwrap_or_default();
        assert!(
            stack
                .iter()
                .all(|line| !line.as_str().unwrap_or("").contains("bpy:")),
            "{err:?}"
        );
    });
}

/// A refused file function says what a script can do instead: every ba command or fs method it
/// names exists, and one with no equivalent says so. One call per family of refused functions.
#[test]
fn refused_file_functions_name_what_exists() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let lib = std::env::temp_dir().join(format!("ba-refused-lib-{}.blend", std::process::id()));
        s.run("D.materials.new('LibMat').use_fake_user = true; return 1;");
        s.ok("session.save", json!({"path": lib, "copy": true}));
        s.ok("session.reset", json!({}));
        let out = s.ok(
            "script.run",
            json!({"code": r#"
            const fail = (f) => { try { f(); return null; } catch (e) { return e.message; } };
            const img = D.images.new("img", 4, 4);
            D.libraries.load(params.lib, {link: true, materials: ["LibMat"]});
            const se = C.scene.sequence_editor_create();
            const dg = C.evaluated_depsgraph_get();
            const vol = D.volumes.new("vol");
            return {
              image: [fail(() => img.save()), fail(() => img.save_render("/tmp/ba-x.png"))],
              unpack: [fail(() => img.unpack())],
              library: [fail(() => D.libraries[0].reload())],
              text: [fail(() => D.texts.load("/tmp/ba-x.txt"))],
              none: [fail(() => dg.debug_stats_gnuplot("/tmp/ba-a", "/tmp/ba-b")), fail(() => vol.grids.load())],
              strips: [fail(() => se.strips.new_image("a", "/tmp/ba-x.png", 1, 1)), fail(() => se.strips.new_sound("s", "/tmp/ba-x.wav", 1, 1))],
            };
            "#, "params": {"lib": lib}}),
        )["result"]
            .clone();
        let commands = s.specs.names();
        let categories: Vec<&str> = commands
            .iter()
            .filter_map(|c| c.split_once('.').map(|(cat, _)| cat))
            .collect();
        let fs_methods = ["fs.read", "fs.write", "fs.list", "fs.exists", "fs.stat"];
        // Whether the message names a real command or fs method (and nothing that isn't one), or
        // says there is none.
        let names_what_exists = |message: &str| {
            let mut named = false;
            for token in message.split(|c: char| !(c.is_ascii_lowercase() || c == '_' || c == '.'))
            {
                let token = token.trim_matches('.');
                let Some((head, _)) = token.split_once('.') else {
                    continue;
                };
                if commands.iter().any(|c| c == token) || fs_methods.contains(&token) {
                    named = true;
                } else {
                    assert!(
                        head != "fs" && !categories.contains(&head),
                        "names '{token}', which is not a ba command: {message}"
                    );
                }
            }
            named || message.contains("no equivalent") || message.contains("no ba command")
        };
        for (family, calls) in out.as_object().unwrap() {
            for message in calls.as_array().unwrap() {
                let message = message
                    .as_str()
                    .unwrap_or_else(|| panic!("{family}: not refused: {out}"));
                assert!(names_what_exists(message), "{family}: {message}");
            }
        }
        // Where ba has a real way, the message names it.
        for (family, name) in [
            ("image", "image.save"),
            ("library", "session.open"),
            ("text", "fs.read"),
        ] {
            assert!(
                out[family][0].as_str().unwrap().contains(name),
                "{family}: {out}"
            );
        }
        assert!(
            out["strips"][1]
                .as_str()
                .unwrap()
                .contains("render.sequence"),
            "{out}"
        );
        let _ = std::fs::remove_file(&lib);
    });
}

/// One ID is one JS object for the run, whatever reached it: a function's result (images.load
/// with check_existing returns the image it already loaded), a collection lookup and a pointer
/// property, before and after RNA function calls (each of which ends the handles' epoch).
#[test]
fn an_id_is_one_object_across_function_calls() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let png = std::env::temp_dir().join(format!("ba-identity-{}.png", std::process::id()));
        image::RgbaImage::from_pixel(2, 2, image::Rgba([10, 20, 30, 255]))
            .save(&png)
            .unwrap();
        let out = s.ok(
            "script.run",
            json!({"code": r#"
            const a = D.images.load(params.png);
            const b = D.images.load(params.png, {check_existing: true});
            const me = D.meshes.new("id_me");
            const ob = D.objects.new("id_ob", me);
            C.scene.collection.objects.link(ob);
            const mat = D.materials.new("id_mat");
            me.materials.append(mat);
            const tex = D.textures.new("id_tex", "IMAGE");
            tex.image = a;
            return {
              load: a === b,
              get: a === D.images.get(a.name),
              object: ob === D.objects.get("id_ob") && ob === C.scene.objects.get("id_ob"),
              data: me === ob.data && me === D.meshes.get("id_me"),
              slot: mat === me.materials[0] && mat === ob.material_slots[0].material,
              pointer: tex.image === a && tex.image === b,
            };
            "#, "params": {"png": png}}),
        )["result"]
            .clone();
        assert_eq!(
            out,
            json!({"load": true, "get": true, "object": true, "data": true, "slot": true, "pointer": true}),
            "{out}"
        );
        let _ = std::fs::remove_file(&png);
    });
}

#[test]
fn named_ids_follow_batch_edits_renames_removals_and_rollback() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let out = s.run(
            r#"
            for (let i = 0; i < 120; i++) {
                C.scene.collection.objects.link(D.objects.new('Batch' + i, null));
            }
            for (let i = 0; i < 120; i++) D.objects.get('Batch' + i).location.x = i;
            for (let i = 0; i < 120; i += 2) {
                const ob = D.objects.get('Batch' + i);
                if (ob.location.x !== i) throw Error('wrong object');
                ob.name = 'Moved' + i;
                if (D.objects.get('Batch' + i) || D.objects.get('Moved' + i) !== ob) throw Error('rename');
            }
            const old = D.objects.get('Moved2');
            D.objects.remove(old, {do_unlink: true});
            const missing = D.objects.get('Moved2');
            const fresh = D.objects.new('Moved2', null);
            return [missing, D.objects.get('moved2'), D.objects.get('Moved2') === fresh,
                    D.objects.get('Moved4').location.x, D.all_ids.get('Batch1').location.x];"#,
        );
        assert_eq!(out, json!([null, null, true, 4, 1]));
        let err = s
            .call(
                "script.run",
                json!({"code": r#"
            D.objects.get('Batch1').name = 'Changed';
            if (!D.objects.get('Changed')) throw Error('missing');
            throw Error('rollback');"#}),
            )
            .unwrap_err();
        assert!(err.message.contains("rollback"));
        assert_eq!(
            s.run("return [D.objects.get('Changed'), D.objects.get('Batch1').location.x]"),
            json!([null, 1])
        );
    });
}

#[test]
fn identical_names_in_libraries_keep_rna_list_order() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let dir = s.state.scratch_dir.clone();
        for (i, name) in ["a.blend", "b.blend"].iter().enumerate() {
            s.ok("session.reset", json!({}));
            s.ok(
                "script.run",
                json!({"params": {"id": i + 1}, "code": r#"
                const ob=D.objects.new('Shared',null);
                ob.pass_index=params.id;
                C.scene.collection.objects.link(ob);"#}),
            );
            s.ok("session.save", json!({"path": dir.join(name)}));
        }
        let result = s.ok(
            "script.run",
            json!({"params": {"dir": dir}, "code": r#"
            const previous = D.objects.get('Shared').pass_index;
            await ba.session.open({path:params.dir+'/a.blend'});
            const local = D.objects.get('Shared');
            D.libraries.load(params.dir+'/b.blend',{objects:['Shared'],link:true});
            return [previous, local.pass_index, D.objects.get('Shared') === local,
                    D.objects.filter(o=>o.name === 'Shared').map(o=>o.pass_index)];"#}),
        );
        assert_eq!(result["result"], json!([2, 1, true, [1, 2]]));
    });
}

/// The graph changes shape, hides an ID across several sparse passes, then updates
/// every object in one batch. Constraints, drivers and descendants must all see the
/// evaluated transforms, including after a relation rebuild.
#[test]
fn sparse_updates_reach_dependents_and_retain_hidden_work() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let seen = s.run(
            r#"
            function empty(name) {
                const ob = D.objects.new(name, null);
                C.scene.collection.objects.link(ob);
                return ob;
            }
            const root = empty('Root'), child = empty('Child'), follower = empty('Follower');
            child.parent = root;
            child.location = [1, 2, 3];
            follower.constraints.new('COPY_LOCATION').target = child;
            const driven = empty('Driven'), d = driven.driver_add('location', 0).driver;
            d.type = 'SCRIPTED';
            const v = d.variables.new();
            v.type = 'TRANSFORMS'; v.name = 'x';
            v.targets[0].id = follower; v.targets[0].transform_type = 'LOC_X';
            d.expression = 'x * 1.5';
            const leaf = empty('Leaf');
            leaf.hide_viewport = true;
            const rest = Array.from({length:64}, (_,i)=>empty('Item'+i));
            C.view_layer.update();
            leaf.location = [7,8,9];
            for (let i=1; i<=16; i++) {
                root.location.x = i;
                if (i===6) rest[1].parent = root;
                if (i===12) D.objects.remove(rest[0],{do_unlink:true});
                C.view_layer.update();
                if (child.matrix_world[0][3] !== i+1 ||
                    follower.matrix_world[0][3] !== i+1 ||
                    driven.matrix_world[0][3] !== (i+1)*1.5)
                    throw Error('stale world transform at '+i);
            }
            leaf.hide_viewport = false;
            for (let i=1;i<rest.length;i++) rest[i].location.z=i;
            C.view_layer.update();
            return [leaf.matrix_world.translation.toArray(),rest[1].matrix_world[0][3],
                    rest.slice(1).every((o,i)=>o.matrix_world[2][3]===i+1)];
        "#,
        );
        assert_eq!(seen, json!([[7, 8, 9], 16, true]));
    });
}

#[test]
fn script_errors_name_the_specific_repair_and_preserve_rollback() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        s.run("bpy.ops.mesh.primitive_cube_add()");
        for (code, repair) in [
            ("C.object.scale = 0.5", "[s, s, s]"),
            ("C.object.location = 1", "ob.location.x"),
            ("C.scene.render.engine = 'EEVEE'", "BLENDER_EEVEE"),
            ("return D.objects.toArray()", "Array.from"),
            ("return D.objects.get('Absent').name", "returns null"),
            (
                "bpy.ops.mesh.primitive_cube_add({siz:2})",
                "id:'mesh.primitive_cube_add'",
            ),
        ] {
            let error = s
                .call(
                    "script.run",
                    json!({"code":format!("C.object.location.x = 4; {code};")}),
                )
                .unwrap_err();
            assert!(
                error
                    .fix_hint
                    .as_deref()
                    .is_some_and(|h| h.contains(repair)),
                "{code}: {error:?}"
            );
            assert_eq!(error.details.unwrap()["rolled_back"], true);
            assert_eq!(s.run("return C.object.location.x;"), 0);
        }
        let err = s
            .call(
                "script.run",
                json!({"code":"throw new Error('artist chose another take')"}),
            )
            .unwrap_err();
        assert!(!err.fix_hint.unwrap_or_default().contains("D.objects"));
    });
}

/// The exporter and script both read through foreach_get. Check against the RNA getter
/// before and after geometry/material changes and for a temporary evaluated mesh.
#[test]
fn bulk_mesh_reads_follow_the_live_mesh_and_its_derived_caches() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let result = s.run(r#"
            const mesh = D.meshes.new('Facets');
            mesh.from_pydata([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[2,0,0]],[],[[0,1,2,3],[1,4,2]]);
            const o = D.objects.new('Facets',mesh);
            C.scene.collection.objects.link(o);
            mesh.materials.append(D.materials.new('Red'));
            mesh.materials.append(D.materials.new('Blue'));
            function verify(m) {
                m.calc_loop_triangles();
                function check(list,prop,width,T) {
                    const dst = new T(list.length*width);
                    list.foreach_get(prop,dst);
                    for(let i=0; i<list.length; i++) {
                        const v = list[i][prop];
                        for (let j=0; j<width; j++) {
                            const expected = width===1 ? v : v[j];
                            if (expected !== dst[width*i+j]) throw Error(prop+' mismatch '+i+','+j);
                        }
                    }
                }
                check(m.vertices,'co',3,Float32Array);
                check(m.vertex_normals,'vector',3,Float32Array);
                check(m.corner_normals,'vector',3,Float32Array);
                check(m.loops,'vertex_index',1,Int32Array);
                for (const key of ['loop_start','loop_total','material_index']) check(m.polygons,key,1,Int32Array);
                check(m.loop_triangles,'loops',3,Int32Array);
                for (const key of ['polygon_index','material_index']) check(m.loop_triangles,key,1,Int32Array);
                return [m.vertices[2].co.z, m.polygons[1].material_index, m.loop_triangles.length];
            }
            const first = verify(mesh);
            const coords=new Float32Array(mesh.vertices.length*3);
            mesh.vertices.foreach_get('co',coords);
            coords[8]=1;
            mesh.vertices.foreach_set('co',coords);
            const normals=new Float32Array(coords.length);
            mesh.vertex_normals.foreach_get('vector',normals);
            if (normals[2]===1) throw Error('stale normal after foreach_set');
            if (normals[2]!==mesh.vertex_normals[0].vector.z) throw Error('normal disagrees with RNA');
            mesh.polygons[1].material_index=1;
            mesh.update();
            C.view_layer.update();
            const second = verify(mesh);
            const ev=o.evaluated_get(C.evaluated_depsgraph_get());
            const third=verify(ev.to_mesh());
            ev.to_mesh_clear();
            return [first,second,third];
        "#);
        assert_eq!(result, json!([[0, 0, 3], [1, 1, 3], [1, 1, 3]]));
    });
}

/// Compare a long-lived dependency graph with a new graph built from the same
/// persisted inputs for every sample. Reopening only happens on the oracle side.
/// Requires stock Blender 5.3 (BA_STOCK_BLENDER or ~/opt/blender/blender) on CPU gate hosts.
#[test]
fn sparse_graph_matches_fresh_full_evaluation() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let dir = s.state.scratch_dir.join("graph");
        std::fs::create_dir_all(&dir).unwrap();
        let setup = dir.join("setup.py");
        std::fs::write(&setup, include_str!("fixtures/depsgraph.py")).unwrap();
        let stock = std::env::var_os("BA_STOCK_BLENDER")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::path::PathBuf::from(std::env::var_os("HOME").unwrap())
                    .join("opt/blender/blender")
            });
        let output = std::process::Command::new(stock)
            .env_remove("LD_LIBRARY_PATH")
            .env_remove("DYLD_LIBRARY_PATH")
            .env_remove("DYLD_FALLBACK_LIBRARY_PATH")
            .args([
                "--background",
                "--factory-startup",
                "--disable-autoexec",
                "--python-exit-code",
                "1",
                "--python",
            ])
            .arg(setup)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{} {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let read = r#"
            C.view_layer.update();
            const graph=C.evaluated_depsgraph_get(), result={};
            for(const name of ['Target','Cut','Wrap','Skin','Bent','Shape','Object','Collection','Instance','Linked','Emitter','Child']){
                const ob=D.objects.get(name);
                if(!ob.visible_get()){result[name]=null;continue;}
                const ev=ob.evaluated_get(graph);
                let hash=0, count=0;
                const mix=x=>{hash=(Math.imul(hash,16777619)^Math.round(x*10000))>>>0;};
                if(ev.type==='MESH'){
                    count=ev.data.vertices.length;
                    const co=new Float32Array(count*3);
                    ev.data.vertices.foreach_get('co',co);
                    for(const n of co)mix(n);
                    for(const p of ev.data.polygons)for(const v of p.vertices)mix(v);
                }
                if(name==='Emitter'){
                    const particles=ev.particle_systems[0].particles;
                    if(particles.length!==5)throw Error('missing particles');
                    for(const p of particles)for(const x of p.location)mix(x);
                }
                result[name]=[ev.matrix_world.toArray(),count,hash];
            }
            return result;
        "#;
        let edit = r#"
            const t=D.objects.get('Target');
            t.location.x=params.x;
            t['drive']=params.x;
            D.objects.get('Path').location.y=params.x;
            D.objects.get('Rig').pose.bones[0].location.x=params.x;
            if(params.dense) for(let i=0;i<128;i++)D.objects.get("Static"+i).location.z=params.x;
            if(params.toggle) C.view_layer.layer_collection.children.get('Toggle').hide_viewport=params.hide;
            if(params.collection) D.collections.get('Toggle').hide_viewport=params.hideCollection;
            if(params.frame) C.scene.frame_set(params.frame);
        "#;
        s.ok("session.open", json!({"path":dir.join("fixture.blend")}));
        let mut samples = Vec::new();
        let mut seed = 163u32;
        for step in 0..16 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let params = json!({
                "x":(1+seed%30) as f64/32., "dense":step==7,
                "toggle":step%4==0, "hide":step%8==0,
                "collection":step==6 || step==7, "hideCollection":step==6,
                "frame":if step%5==0 {1+step/5} else {0}
            });
            let path = dir.join(format!("sample-{step}.blend"));
            let got = s.ok(
                "script.run",
                json!({"code":format!("{edit}{read}"),"params":params}),
            )["result"]
                .clone();
            s.ok("session.save", json!({"path":path,"copy":true}));
            assert_eq!(
                got["Child"].is_null(),
                step % 8 < 4 || step == 6,
                "visibility at {step}"
            );
            samples.push((path, got));
        }
        for name in [
            "Cut",
            "Wrap",
            "Skin",
            "Bent",
            "Shape",
            "Object",
            "Collection",
            "Instance",
            "Emitter",
            "Child",
        ] {
            assert!(
                samples.windows(2).any(|w| w[0].1[name] != w[1].1[name]),
                "fixture did not exercise {name}"
            );
        }
        for (path, expected) in samples {
            s.ok("session.open", json!({"path":path}));
            let full = s.run(read);
            for (name, sparse) in expected.as_object().unwrap() {
                assert_eq!(sparse, &full[name], "{path:?}: {name}");
            }
        }
    });
}
