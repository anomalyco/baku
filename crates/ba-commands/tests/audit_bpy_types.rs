//! _bpy_types.py in the script binding: collection index assignment (cset), the members bpy adds
//! over RNA (children_recursive, users_scene, users_dupli_group, bone geometry, mesh creases and
//! keys, Library.users_id, Texture users), the write-through matrix row, stale handles after
//! session.open, and read-only runs that leave the scene and the saved file alone. GPU-free, on
//! the shared engine.
#![cfg(feature = "script")]

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, CommandError};
use ba_spec::SpecRegistry;
use blender_sys::{BlenderEngine, shared_engine};
use serde_json::{Value, json};

/// An installed library older than the binding runs scripts without D and C; skip then.
fn rna_available() -> bool {
    let available = blender_sys::rna::available();
    if !available {
        eprintln!("skipped: {}", blender_sys::rna::UNAVAILABLE);
    }
    available
}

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
            state: SessionState::new("teartest-audit-bpy"),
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

    /// The whole result of a script.run.
    fn run_full(&mut self, code: &str) -> Value {
        self.ok("script.run", json!({"code": code}))
    }
}

fn names(value: &Value) -> Vec<String> {
    value
        .as_array()
        .unwrap_or_else(|| panic!("not an array: {value}"))
        .iter()
        .map(|v| v.as_str().unwrap_or_default().to_string())
        .collect()
}

fn floats(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap_or_else(|| panic!("not an array: {value}"))
        .iter()
        .map(|v| v.as_f64().unwrap_or(f64::NAN))
        .collect()
}

fn near(got: &[f64], want: &[f64]) -> bool {
    got.len() == want.len() && got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-4)
}

fn unit(value: &Value) -> bool {
    let v = floats(value);
    let norm = v.iter().map(|n| n * n).sum::<f64>().sqrt();
    v.len() == 3 && (norm - 1.0).abs() < 1e-4
}

#[test]
fn collection_index_assignment_is_bpy() {
    shared_engine(false, |eng| {
        if !rna_available() {
            return;
        }
        let mut s = Session::new(eng);
        let out = s.run(
            r#"const me = D.meshes.new('slots');
            const mat1 = D.materials.new('m1');
            const mat2 = D.materials.new('m2');
            const ob = D.objects.new('slots_ob', me);
            C.scene.collection.objects.link(ob);
            me.materials.append(mat1);
            const out = {};
            me.materials[0] = mat2;
            out.first = me.materials[0].name;
            me.materials[0] = null;
            out.cleared = me.materials[0];
            me.materials[0] = mat1;
            out.replaced = me.materials[0].name;
            me.materials.append(mat2);
            me.materials[-1] = mat1;
            out.last = me.materials[me.materials.length - 1].name;
            const curve = D.curves.new('cv', 'CURVE');
            curve.materials.append(mat1);
            curve.materials[0] = mat2;
            out.curve = curve.materials[0].name;
            try { me.materials[9] = mat1; out.range = null; } catch (e) { out.range = [e.code, e.message]; }
            try { D.objects[0] = ob; out.readonly = null; } catch (e) { out.readonly = [e.code, e.message]; }
            try { me.materials['face'] = mat1; out.keyed = null; } catch (e) { out.keyed = [e.code, e.message]; }
            return out;"#,
        );
        assert_eq!(out["first"], json!("m2"), "{out}");
        assert_eq!(out["cleared"], Value::Null, "{out}");
        assert_eq!(out["replaced"], json!("m1"), "{out}");
        assert_eq!(out["last"], json!("m1"), "{out}");
        assert_eq!(out["curve"], json!("m2"), "{out}");
        assert_eq!(out["range"][0], json!("RNA_INDEX"), "{out}");
        assert_eq!(out["readonly"][0], json!("RNA_TYPE"), "{out}");
        assert!(
            out["readonly"][1]
                .as_str()
                .unwrap_or_default()
                .contains("does not support index assignment"),
            "{out}"
        );
        assert_eq!(out["keyed"][0], json!("RNA_TYPE"), "{out}");
    });
}

#[test]
fn object_and_collection_members() {
    shared_engine(false, |eng| {
        if !rna_available() {
            return;
        }
        let mut s = Session::new(eng);
        let out = s.run(
            r#"const root = D.objects.new('Root', null);
            const child = D.objects.new('Child', null);
            const grand = D.objects.new('Grand', null);
            const other = D.objects.new('Other', null);
            for (const ob of [root, child, grand, other]) { C.scene.collection.objects.link(ob); }
            child.parent = root;
            grand.parent = child;
            const p = D.collections.new('P');
            const c1 = D.collections.new('C1');
            const c2 = D.collections.new('C2');
            C.scene.collection.children.link(p);
            p.children.link(c1);
            c1.children.link(c2);
            c1.objects.link(other);
            const inst = D.objects.new('Inst', null);
            inst.instance_type = 'COLLECTION';
            inst.instance_collection = c1;
            C.scene.collection.objects.link(inst);
            return {
              scene: C.scene.name,
              children_recursive: root.children_recursive.map((o) => o.name),
              leaf: other.children_recursive.length,
              users_scene: other.users_scene.map((s) => s.name),
              coll_recursive: p.children_recursive.map((c) => c.name),
              dupli: c1.users_dupli_group.map((o) => o.name),
              no_dupli: p.users_dupli_group.length,
            };"#,
        );
        assert_eq!(
            names(&out["children_recursive"]),
            vec!["Child", "Grand"],
            "{out}"
        );
        assert_eq!(out["leaf"], json!(0), "{out}");
        assert_eq!(
            names(&out["users_scene"]),
            vec![out["scene"].as_str().unwrap()],
            "{out}"
        );
        assert_eq!(names(&out["coll_recursive"]), vec!["C1", "C2"], "{out}");
        assert_eq!(names(&out["dupli"]), vec!["Inst"], "{out}");
        assert_eq!(out["no_dupli"], json!(0), "{out}");
    });
}

#[test]
fn bone_pose_and_edit_bone_members() {
    shared_engine(false, |eng| {
        if !rna_available() {
            return;
        }
        let mut s = Session::new(eng);
        let out = s.run(
            r#"const arm = D.armatures.new('Arm');
            const rig = D.objects.new('Rig', arm);
            C.scene.collection.objects.link(rig);
            C.view_layer.objects.active = rig;
            rig.select_set(true);
            await bpy.ops.object.mode_set({mode: 'EDIT'}, {object: rig});
            const root = arm.edit_bones.new('root');
            root.head = [0, 0, 0];
            root.tail = [0, 0, 2];
            const spine = arm.edit_bones.new('spine.001');
            spine.head = [0, 0, 2];
            spine.tail = [0, 0, 3];
            spine.parent = root;
            const tip = arm.edit_bones.new('tip');
            tip.head = [0, 0, 3];
            tip.tail = [0, 0, 4];
            tip.parent = spine;
            const edit = {
              children: root.children.map((b) => b.name),
              recursive: root.children_recursive.map((b) => b.name),
              parents: tip.parent_recursive.map((b) => b.name),
              basename: spine.basename,
              center: spine.center.toArray(),
              vector: spine.vector.toArray(),
              axes: [root.x_axis.toArray(), root.y_axis.toArray(), root.z_axis.toArray()],
              index: [tip.parent_index(spine), tip.parent_index(root), root.parent_index(root)],
            };
            root.translate([1, 0, 0]);
            edit.moved = [root.head.toArray(), root.tail.toArray()];
            const from = arm.edit_bones.new('from');
            from.head = [0, 0, 0];
            from.tail = [0, 2, 0];
            const to = arm.edit_bones.new('to');
            to.head = [0, 0, 0];
            to.tail = [0, 0, 1];
            to.roll = 0.5;
            from.align_orientation(to);
            edit.aligned = [from.tail.toArray(), from.roll];
            from.transform(Matrix.Translation([2, 0, 0]));
            edit.transformed = [from.head.toArray(), from.tail.toArray()];
            await bpy.ops.object.mode_set({mode: 'OBJECT'}, {object: rig});
            C.view_layer.update();
            const boneRoot = arm.bones.get('root');
            const boneSpine = arm.bones.get('spine.001');
            const boneTip = arm.bones.get('tip');
            const poseRoot = rig.pose.bones.get('root');
            const poseSpine = rig.pose.bones.get('spine.001');
            const poseTip = rig.pose.bones.get('tip');
            const c1 = arm.collections.new('upper');
            const c2 = arm.collections.new('inner', c1);
            c1.assign(boneRoot);
            c2.assign(boneSpine);
            return {
              edit,
              bone: {
                children: boneRoot.children.map((b) => b.name),
                recursive: boneRoot.children_recursive.map((b) => b.name),
                parents: boneTip.parent_recursive.map((b) => b.name),
                basename: boneSpine.basename,
                center: boneSpine.center.toArray(),
                vector: boneSpine.vector.toArray(),
                head: boneSpine.head.toArray(),
                tail: boneSpine.tail.toArray(),
                axes: [boneRoot.x_axis.toArray(), boneRoot.y_axis.toArray(), boneRoot.z_axis.toArray()],
                index: [boneTip.parent_index(boneSpine), boneTip.parent_index(boneRoot)],
              },
              pose: {
                children: poseRoot.children.map((b) => b.name),
                recursive: poseRoot.children_recursive.map((b) => b.name),
                parents: poseTip.parent_recursive.map((b) => b.name),
                basename: poseSpine.basename,
                center: poseSpine.center.toArray(),
                vector: poseSpine.vector.toArray(),
                head: poseSpine.head.toArray(),
                tail: poseSpine.tail.toArray(),
                axes: [poseRoot.x_axis.toArray(), poseRoot.y_axis.toArray(), poseRoot.z_axis.toArray()],
                index: [poseTip.parent_index(poseSpine), poseTip.parent_index(poseRoot)],
              },
              bones_recursive: c1.bones_recursive.map((b) => b.name).sort(),
              inner: c2.bones_recursive.map((b) => b.name),
            };"#,
        );
        let edit = &out["edit"];
        assert_eq!(names(&edit["children"]), vec!["spine.001"], "{out}");
        assert_eq!(names(&edit["recursive"]), vec!["spine.001", "tip"], "{out}");
        assert_eq!(names(&edit["parents"]), vec!["spine.001", "root"], "{out}");
        assert_eq!(edit["basename"], json!("spine"), "{out}");
        assert_eq!(floats(&edit["center"]), vec![0.0, 0.0, 2.5], "{out}");
        assert_eq!(floats(&edit["vector"]), vec![0.0, 0.0, 1.0], "{out}");
        for (i, axis) in edit["axes"].as_array().unwrap().iter().enumerate() {
            assert!(unit(axis), "edit axis {i} is not unit: {out}");
        }
        assert!(
            near(&floats(&edit["axes"][1]), &[0.0, 0.0, 1.0]),
            "y_axis is the bone direction: {out}"
        );
        assert_eq!(floats(&edit["index"]), vec![1.0, 2.0, 0.0], "{out}");
        assert_eq!(floats(&edit["moved"][0]), vec![1.0, 0.0, 0.0], "{out}");
        assert_eq!(floats(&edit["moved"][1]), vec![1.0, 0.0, 2.0], "{out}");
        assert_eq!(floats(&edit["aligned"][0]), vec![0.0, 0.0, 2.0], "{out}");
        assert!(
            (edit["aligned"][1].as_f64().unwrap() - 0.5).abs() < 1e-6,
            "{out}"
        );
        assert_eq!(
            floats(&edit["transformed"][0]),
            vec![2.0, 0.0, 0.0],
            "{out}"
        );
        assert_eq!(
            floats(&edit["transformed"][1]),
            vec![2.0, 0.0, 2.0],
            "{out}"
        );

        for kind in ["bone", "pose"] {
            let b = &out[kind];
            assert_eq!(names(&b["children"]), vec!["spine.001"], "{kind}: {out}");
            assert_eq!(
                names(&b["recursive"]),
                vec!["spine.001", "tip"],
                "{kind}: {out}"
            );
            assert_eq!(
                names(&b["parents"]),
                vec!["spine.001", "root"],
                "{kind}: {out}"
            );
            assert_eq!(b["basename"], json!("spine"), "{kind}: {out}");
            // center and vector are the bone's own head and tail, as _bpy_types.py computes them.
            let head = floats(&b["head"]);
            let tail = floats(&b["tail"]);
            let center: Vec<f64> = head.iter().zip(&tail).map(|(h, t)| (h + t) * 0.5).collect();
            let vector: Vec<f64> = tail.iter().zip(&head).map(|(t, h)| t - h).collect();
            assert!(near(&floats(&b["center"]), &center), "{kind}: {out}");
            assert!(near(&floats(&b["vector"]), &vector), "{kind}: {out}");
            for (i, axis) in b["axes"].as_array().unwrap().iter().enumerate() {
                assert!(unit(axis), "{kind} axis {i} is not unit: {out}");
            }
            assert_eq!(floats(&b["index"]), vec![1.0, 2.0], "{kind}: {out}");
            if kind == "pose" {
                let norm = vector.iter().map(|n| n * n).sum::<f64>().sqrt();
                let unit_vector: Vec<f64> = vector.iter().map(|n| n / norm).collect();
                assert!(
                    near(&floats(&b["axes"][1]), &unit_vector),
                    "{kind} y_axis is the bone direction: {out}"
                );
            }
        }
        assert_eq!(
            names(&out["bones_recursive"]),
            vec!["root", "spine.001"],
            "{out}"
        );
        assert_eq!(names(&out["inner"]), vec!["spine.001"], "{out}");
    });
}

#[test]
fn mesh_keys_and_creases() {
    shared_engine(false, |eng| {
        if !rna_available() {
            return;
        }
        let mut s = Session::new(eng);
        let out = s.run(
            r#"const me = D.meshes.new('grid');
            me.from_pydata(
              [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
              [[0, 1], [1, 2], [2, 3], [3, 0], [0, 2]],
              [[0, 1, 2, 3]]);
            C.scene.collection.objects.link(D.objects.new('grid_ob', me));
            me.calc_loop_triangles();
            const tri = me.loop_triangles[0];
            const corners = tri.vertices.toArray();
            const co = corners.map((i) => me.vertices[i].co.toArray());
            const out = {
              edge_keys: me.edge_keys,
              edge: me.edges[0].key,
              poly_keys: me.polygons[0].edge_keys,
              loops: me.polygons[0].loop_indices,
              corners: corners.length,
              tri_center: tri.center.toArray(),
              tri_average: [0, 1, 2].map((c) => (co[0][c] + co[1][c] + co[2][c]) / 3),
              tri_keys: tri.edge_keys,
            };
            out.no_verts = me.vertex_creases;
            out.vert_attr = ((a) => [a.name, a.domain, a.data_type])(me.vertex_creases_ensure());
            me.vertex_creases.data[0].value = 0.5;
            out.vert_value = me.vertex_creases.data[0].value;
            me.vertex_creases_remove();
            out.vert_gone = me.vertex_creases;
            out.edge_attr = ((a) => [a.name, a.domain, a.data_type])(me.edge_creases_ensure());
            me.edge_creases.data[1].value = 0.25;
            out.edge_value = me.edge_creases.data[1].value;
            me.edge_creases_remove();
            out.edge_gone = me.edge_creases;
            out.mask_attr = ((a) => [a.name, a.domain, a.data_type])(me.vertex_paint_mask_ensure());
            me.vertex_paint_mask.data[2].value = 0.75;
            out.mask_value = me.vertex_paint_mask.data[2].value;
            me.vertex_paint_mask_remove();
            out.mask_gone = me.vertex_paint_mask;
            return out;"#,
        );
        assert_eq!(
            out["edge_keys"],
            json!([[0, 1], [1, 2], [2, 3], [0, 3], [0, 2]]),
            "{out}"
        );
        assert_eq!(out["edge"], json!([0, 1]), "{out}");
        assert_eq!(
            out["poly_keys"],
            json!([[0, 1], [1, 2], [2, 3], [0, 3]]),
            "{out}"
        );
        assert_eq!(out["loops"], json!([0, 1, 2, 3]), "{out}");
        assert_eq!(out["corners"], json!(3), "{out}");
        assert!(
            near(&floats(&out["tri_center"]), &floats(&out["tri_average"])),
            "a loop triangle's center is the average of its corners: {out}"
        );
        assert_eq!(out["tri_keys"].as_array().unwrap().len(), 3, "{out}");
        assert_eq!(out["no_verts"], Value::Null, "{out}");
        assert_eq!(
            out["vert_attr"],
            json!(["crease_vert", "POINT", "FLOAT"]),
            "{out}"
        );
        assert!(
            (out["vert_value"].as_f64().unwrap() - 0.5).abs() < 1e-6,
            "{out}"
        );
        assert_eq!(out["vert_gone"], Value::Null, "{out}");
        assert_eq!(
            out["edge_attr"],
            json!(["crease_edge", "EDGE", "FLOAT"]),
            "{out}"
        );
        assert!(
            (out["edge_value"].as_f64().unwrap() - 0.25).abs() < 1e-6,
            "{out}"
        );
        assert_eq!(out["edge_gone"], Value::Null, "{out}");
        assert_eq!(
            out["mask_attr"],
            json!([".sculpt_mask", "POINT", "FLOAT"]),
            "{out}"
        );
        assert!(
            (out["mask_value"].as_f64().unwrap() - 0.75).abs() < 1e-6,
            "{out}"
        );
        assert_eq!(out["mask_gone"], Value::Null, "{out}");
    });
}

#[test]
fn matrix_row_writes_through() {
    shared_engine(false, |eng| {
        if !rna_available() {
            return;
        }
        let mut s = Session::new(eng);
        let out = s.run(
            r#"const me = D.meshes.new('mover_me');
            const ob = D.objects.new('Mover', me);
            C.scene.collection.objects.link(ob);
            ob.location = [0, 0, 0];
            const m = ob.matrix_world;
            m[0][3] = 5;
            ob.matrix_world = m;
            C.view_layer.update();
            const row = m[0];
            const shape = [row.toArray().length, row.toArray(), [...m[1]], row.slice(0, 2), row.map((v) => v)];
            m[0] = [1, 0, 0, 7];
            return {
              shape,
              location: ob.location.toArray(),
              moved: ob.matrix_world[0][3],
              row3: m[0][3],
              rowSet: m[0].toArray(),
            };"#,
        );
        assert_eq!(out["shape"][0], json!(4), "{out}");
        assert_eq!(out["shape"][1], json!([1, 0, 0, 5]), "{out}");
        assert_eq!(out["shape"][2], json!([0, 1, 0, 0]), "{out}");
        assert_eq!(out["shape"][3], json!([1, 0]), "{out}");
        assert_eq!(out["shape"][4], json!([1, 0, 0, 5]), "{out}");
        // The Matrix is ob's, as bpy's: writing its row moves ob.
        assert_eq!(floats(&out["location"]), vec![7.0, 0.0, 0.0], "{out}");
        assert!((out["moved"].as_f64().unwrap() - 7.0).abs() < 1e-4, "{out}");
        assert_eq!(
            out["row3"],
            json!(7),
            "writing the row keeps it live: {out}"
        );
        assert_eq!(out["rowSet"], json!([1, 0, 0, 7]), "{out}");
    });
}

#[test]
fn texture_users_and_library_users_id() {
    shared_engine(false, |eng| {
        if !rna_available() {
            return;
        }
        let mut s = Session::new(eng);
        let dir = std::env::temp_dir().join(format!("ba_audit_lib_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let library = dir.join("library.blend");
        let path = library.to_string_lossy().to_string();
        s.ok(
            "script.run",
            json!({"code": "C.scene.collection.objects.link(D.objects.new('LibOb', null)); return 1"}),
        );
        s.ok("session.save", json!({"path": path}));
        s.ok("session.reset", json!({}));
        let out = s.run(&format!(
            r#"const tex = D.textures.new('Tex', 'IMAGE');
                const mat = D.materials.new('Mat');
                const me = D.meshes.new('tex_me');
                const ob = D.objects.new('TexOb', me);
                C.scene.collection.objects.link(ob);
                const mod = ob.modifiers.new('Displace', 'DISPLACE');
                mod.texture = tex;
                const empty = {{
                  textures: tex.users_material.map((m) => m.name),
                  modifiers: tex.users_object_modifier.map((o) => o.name),
                  local: mat.library,
                }};
                const got = D.libraries.load({path:?}, {{objects: ['LibOb'], link: true}});
                const lib = D.libraries[0];
                const users = lib.users_id;
                empty.linked = got.objects.map((o) => o.name);
                empty.libraries = D.libraries.length;
                empty.users = users.map((id) => id.name);
                empty.same_library = users.every((id) => id.library.name === lib.name);
                return empty;"#
        ));
        assert_eq!(out["textures"], json!([]), "{out}");
        assert_eq!(names(&out["modifiers"]), vec!["TexOb"], "{out}");
        assert_eq!(out["local"], Value::Null, "{out}");
        assert_eq!(names(&out["linked"]), vec!["LibOb"], "{out}");
        assert_eq!(out["libraries"], json!(1), "{out}");
        assert!(names(&out["users"]).contains(&"LibOb".to_string()), "{out}");
        assert_eq!(out["same_library"], json!(true), "{out}");
        let _ = std::fs::remove_dir_all(&dir);
    });
}

#[test]
fn stale_scene_handle_after_session_open() {
    shared_engine(false, |eng| {
        if !rna_available() {
            return;
        }
        let mut s = Session::new(eng);
        let dir = std::env::temp_dir().join(format!("ba_audit_open_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let blend = dir.join("stale.blend");
        let path = blend.to_string_lossy().to_string();
        s.ok(
            "script.run",
            json!({"code": "C.scene.collection.objects.link(D.objects.new('Kept', null)); return 1"}),
        );
        s.ok("session.save", json!({"path": path}));
        let out = s.run(&format!(
            r#"const held = C.scene;
            await ba.session.open({{path: {path:?}}});
            try {{ held.name; return {{thrown: false}}; }} catch (e) {{ return {{thrown: true, code: e.code, message: e.message}}; }}"#
        ));
        assert_eq!(out["thrown"], json!(true), "{out}");
        assert_eq!(out["code"], json!("RNA_REMOVED"), "{out}");
        let message = out["message"].as_str().unwrap_or_default();
        assert!(message.contains("session.open"), "{out}");
        assert!(message.contains("re-read"), "{out}");
        let _ = std::fs::remove_dir_all(&dir);
    });
}

#[test]
fn read_only_runs_leave_the_file_alone() {
    shared_engine(false, |eng| {
        if !rna_available() {
            return;
        }
        let mut s = Session::new(eng);
        let dir = std::env::temp_dir().join(format!("ba_audit_ro_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let blend = dir.join("readonly.blend");
        s.ok(
            "script.run",
            json!({"code": r#"const me = D.meshes.new('Skin');
            me.from_pydata([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [], [[0, 1, 2]]);
            const ob = D.objects.new('Skin', me);
            C.scene.collection.objects.link(ob);
            ob.vertex_groups.new({name: 'all'});
            await bulk.vertex_groups({object: 'Skin', groups: [{name: 'all', weights: new Float32Array([1, 1, 1])}]});
            return 1;"#}),
        );
        s.ok("session.save", json!({"path": blend.to_string_lossy()}));
        let mtime = std::fs::metadata(&blend)
            .expect("saved")
            .modified()
            .expect("mtime");
        s.state.dirty = false;

        let out = s.run_full(
            r#"const me = C.scene.objects.get('Skin').data;
            const weights = await bulk.vertex_group_weights({object: 'Skin'});
            return {
              faces: me.polygons.length,
              vertices: weights.vertices,
              groups: weights.groups.map((g) => [g.name, g.weights.length]),
              objects: D.objects.length,
            };"#,
        );
        assert_eq!(out["result"]["faces"], json!(1), "{out}");
        assert_eq!(out["result"]["vertices"], json!(3), "{out}");
        assert_eq!(out["result"]["groups"], json!([["all", 3]]), "{out}");
        assert!(
            !s.state.dirty,
            "a read-only run left the session dirty: {out}"
        );
        assert!(
            out.get("changed").is_none(),
            "a read-only run reported changes: {out}"
        );
        let after = std::fs::metadata(&blend)
            .expect("saved")
            .modified()
            .expect("mtime");
        assert_eq!(after, mtime, "a read-only run rewrote the saved .blend");
        let _ = std::fs::remove_dir_all(&dir);
    });
}

/// Blender 5.3 nodes-modifier inputs are mod.properties.inputs.<identifier>.value (with .type /
/// .attribute_name), not the 4.x ID-property alias mod["Socket_2"]: each input drives the
/// evaluated mesh, a driver on the value path evaluates, and the alias errors with the hint.
/// One encoded handle is one JS object within a run: ob === D.objects.get(ob.name).
#[test]
fn nodes_modifier_inputs_and_wrapper_identity() {
    shared_engine(false, |eng| {
        if !rna_available() {
            return;
        }
        let mut s = Session::new(eng);

        // One handle, one JS object: the same data-block compares === within a run.
        let identity = s.run(
            r#"const me = D.meshes.new('IdentMe');
            me.from_pydata([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [], [[0, 1, 2]]);
            const ob = D.objects.new('IdentOb', me);
            C.scene.collection.objects.link(ob);
            C.view_layer.objects.active = ob;
            return {get: ob === D.objects.get(ob.name),
                    active: ob === C.view_layer.objects.active,
                    other: ob === D.objects.get('IdentMe')};"#,
        );
        assert_eq!(identity["get"], json!(true), "{identity}");
        assert_eq!(identity["active"], json!(true), "{identity}");
        assert_eq!(identity["other"], json!(false), "{identity}");

        let out = s.run(
            r#"const ng = D.node_groups.new('GeoInputs', 'GeometryNodeTree');
            ng.interface.new_socket('Geometry', {in_out: 'INPUT', socket_type: 'NodeSocketGeometry'});
            ng.interface.new_socket('Geometry', {in_out: 'OUTPUT', socket_type: 'NodeSocketGeometry'});
            const amount = ng.interface.new_socket('Amount', {in_out: 'INPUT', socket_type: 'NodeSocketFloat'});
            const count = ng.interface.new_socket('Count', {in_out: 'INPUT', socket_type: 'NodeSocketInt'});
            const toggle = ng.interface.new_socket('Toggle', {in_out: 'INPUT', socket_type: 'NodeSocketBool'});
            const source = ng.interface.new_socket('Source', {in_out: 'INPUT', socket_type: 'NodeSocketObject'});
            const material = ng.interface.new_socket('Mat', {in_out: 'INPUT', socket_type: 'NodeSocketMaterial'});
            const gi = ng.nodes.new('NodeGroupInput');
            const go = ng.nodes.new('NodeGroupOutput');
            const xyz = ng.nodes.new('ShaderNodeCombineXYZ');
            const setpos = ng.nodes.new('GeometryNodeSetPosition');
            const grid = ng.nodes.new('GeometryNodeMeshGrid');
            const info = ng.nodes.new('GeometryNodeObjectInfo');
            const sw = ng.nodes.new('GeometryNodeSwitch');
            sw.input_type = 'GEOMETRY';
            const join2 = ng.nodes.new('GeometryNodeJoinGeometry');
            const join3 = ng.nodes.new('GeometryNodeJoinGeometry');
            const setmat = ng.nodes.new('GeometryNodeSetMaterial');
            ng.links.new(gi.outputs[0], setpos.inputs['Geometry']);
            ng.links.new(xyz.outputs[0], setpos.inputs['Offset']);
            ng.links.new(gi.outputs.get(amount.identifier), xyz.inputs['X']);
            ng.links.new(gi.outputs.get(count.identifier), grid.inputs['Vertices X']);
            grid.inputs['Vertices Y'].default_value = 2;
            ng.links.new(gi.outputs.get(source.identifier), info.inputs['Object']);
            ng.links.new(grid.outputs[0], join2.inputs[0]);
            ng.links.new(info.outputs['Geometry'], join2.inputs[0]);
            ng.links.new(gi.outputs.get(toggle.identifier), sw.inputs['Switch']);
            ng.links.new(grid.outputs[0], sw.inputs['False']);
            ng.links.new(join2.outputs[0], sw.inputs['True']);
            ng.links.new(setpos.outputs[0], join3.inputs[0]);
            ng.links.new(sw.outputs[0], join3.inputs[0]);
            ng.links.new(join3.outputs[0], setmat.inputs['Geometry']);
            ng.links.new(gi.outputs.get(material.identifier), setmat.inputs['Material']);
            ng.links.new(setmat.outputs[0], go.inputs[0]);

            const mesh = D.meshes.new('GeoMe');
            mesh.from_pydata([[-1, 0, 0], [1, 0, 0], [0, 1, 0]], [], [[0, 1, 2]]);
            const ob = D.objects.new('GeoOb', mesh);
            C.scene.collection.objects.link(ob);
            const cube = D.meshes.new('GeoSource');
            cube.from_pydata([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], [], [[0, 1, 2, 3]]);
            const sourceOb = D.objects.new('GeoSource', cube);
            C.scene.collection.objects.link(sourceOb);
            const mat = D.materials.new('GeoMat');
            const mod = ob.modifiers.new('GeoInputs', 'NODES');
            mod.node_group = ng;
            const inp = mod.properties.inputs;
            const evaluated = () => {
              C.view_layer.update();
              return ob.evaluated_get(C.evaluated_depsgraph_get()).data;
            };
            // Before the switch adds the grid and the source object, vertex 0 is the base mesh's.
            const first = () => [evaluated().vertices.length, evaluated().vertices.get(0).co.x];
            const out = {};

            out.base = first();
            inp[amount.identifier].value = 2;
            out.amount = first();
            const attribute = mesh.attributes.new('off', 'FLOAT', 'POINT');
            attribute.data.foreach_set('value', new Float32Array([5, 5, 5]));
            inp[amount.identifier].type = 'ATTRIBUTE';
            inp[amount.identifier].attribute_name = 'off';
            out.attribute = first();
            out.attributeType = [inp[amount.identifier].type, inp[amount.identifier].attribute_name];
            inp[amount.identifier].type = 'VALUE';
            out.value = first();

            const path = 'modifiers[\"GeoInputs\"].properties.inputs.' + amount.identifier + '.value';
            const fc = ob.driver_add(path);
            fc.driver.type = 'SCRIPTED';
            fc.driver.expression = '5';
            out.driver = first();
            fc.driver.expression = '1+2';
            out.driver2 = first();
            out.path = path;

            inp[count.identifier].value = 3;
            out.count = evaluated().vertices.length;
            inp[toggle.identifier].value = true;
            out.toggleEmpty = evaluated().vertices.length;
            inp[source.identifier].value = sourceOb;
            out.source = evaluated().vertices.length;
            inp[toggle.identifier].value = false;
            out.toggleOff = evaluated().vertices.length;
            inp[toggle.identifier].value = true;
            out.toggleOn = evaluated().vertices.length;
            inp[material.identifier].value = mat;
            out.material = evaluated().materials.filter((m) => m !== null).map((m) => m.name);
            out.types = [inp[amount.identifier].type, inp[count.identifier].type,
                         inp[toggle.identifier].type, inp[source.identifier].type,
                         inp[material.identifier].type];

            try { mod['Socket_2'] = 1; out.alias = null; }
            catch (e) { out.alias = [e.code, e.message]; }
            out.ids = [amount.identifier, count.identifier, toggle.identifier,
                       source.identifier, material.identifier];
            return out;"#,
        );

        assert!(near(&floats(&out["base"]), &[3.0, -1.0]), "{out}");
        assert!(
            near(&floats(&out["amount"]), &[3.0, 1.0]),
            "the float input offsets the mesh: {out}"
        );
        assert!(
            near(&floats(&out["attribute"]), &[3.0, 4.0]),
            "type ATTRIBUTE with attribute_name reads the mesh attribute: {out}"
        );
        assert_eq!(out["attributeType"], json!(["ATTRIBUTE", "off"]), "{out}");
        assert!(
            near(&floats(&out["value"]), &[3.0, 1.0]),
            "back to the value: {out}"
        );
        assert!(
            near(&floats(&out["driver"]), &[3.0, 4.0]),
            "a driver on properties.inputs.<id>.value sets the input: {out}"
        );
        assert!(
            near(&floats(&out["driver2"]), &[3.0, 2.0]),
            "re-evaluated expression: {out}"
        );
        assert_eq!(
            out["path"],
            json!(format!(
                "modifiers[\"GeoInputs\"].properties.inputs.{}.value",
                out["ids"][0].as_str().unwrap_or_default()
            )),
            "{out}"
        );
        assert_eq!(
            out["count"],
            json!(9),
            "the int input sizes the grid: {out}"
        );
        assert_eq!(
            out["toggleEmpty"],
            json!(9),
            "the bool input alone adds nothing without an object: {out}"
        );
        assert_eq!(
            out["source"],
            json!(13),
            "the object input adds its geometry: {out}"
        );
        assert_eq!(
            out["toggleOff"],
            json!(9),
            "the bool input switches the object geometry out: {out}"
        );
        assert_eq!(
            out["toggleOn"],
            json!(13),
            "the bool input switches it back in: {out}"
        );
        assert_eq!(names(&out["material"]), vec!["GeoMat"], "{out}");
        assert_eq!(
            names(&out["types"]),
            ["VALUE", "VALUE", "VALUE", "VALUE", "VALUE"],
            "{out}"
        );
        let alias = out["alias"].as_array().expect("the alias errors");
        assert_eq!(alias[0], json!("RNA_TYPE"), "{out}");
        assert!(
            alias[1]
                .as_str()
                .unwrap_or_default()
                .contains("mod.properties.inputs"),
            "the error points at the 5.3 API: {out}"
        );

        // The 5.3 output kinds: closest_point_on_mesh's Vectors are mathutils Vectors, as in bpy.
        let hit = s.run(
            r#"const ob = D.objects.get('GeoSource');
            const [hit, loc, norm, idx] = ob.closest_point_on_mesh([0, 0, 5]);
            const [chit, cloc, cnorm, cidx, cob, cmat] = C.scene.ray_cast(C.evaluated_depsgraph_get(), [-0.5, -0.5, 5], [0, 0, -1]);
            return {hit: hit, loc: [loc.x, loc.y, loc.z], sub: loc.sub(Vector([0, 0, 1])).toArray(),
                    norm: [norm.x, norm.y, norm.z], idx: typeof norm.normalized,
                    normZ: norm.z,
                    scene: [chit, cloc.x, cloc.y, cloc.z, cidx, cob && cob.name, typeof cmat.inverted]};"#,
        );
        assert_eq!(hit["hit"], json!(true), "{hit}");
        assert!(near(&floats(&hit["loc"]), &[0.0, 0.0, 0.0]), "{hit}");
        assert!(
            near(&floats(&hit["sub"]), &[0.0, 0.0, -1.0]),
            "loc.sub is mathutils: {hit}"
        );
        assert!(near(&floats(&hit["norm"]), &[0.0, 0.0, 1.0]), "{hit}");
        assert!(
            (hit["normZ"].as_f64().unwrap_or(f64::NAN) - 1.0).abs() < 1e-4,
            "norm.z: {hit}"
        );
        assert_eq!(hit["idx"], json!("function"), "norm is a Vector: {hit}");
        let scene = hit["scene"].as_array().expect("the scene ray");
        assert_eq!(scene[0], json!(true), "{hit}");
        for (i, want) in [(1, -0.5), (2, -0.5), (3, 0.0)] {
            assert!(
                (scene[i].as_f64().unwrap_or(f64::NAN) - want).abs() < 1e-4,
                "the scene ray hit the quad at {want}: {hit}"
            );
        }
        assert_eq!(scene[4], json!(0), "{hit}");
        assert_eq!(scene[5], json!("GeoOb"), "the hit object: {hit}");
        assert_eq!(
            scene[6],
            json!("function"),
            "the hit matrix is mathutils: {hit}"
        );
    });
}
