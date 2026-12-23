//! Regression coverage for degenerate repeated-vertex faces, error fidelity,
//! and the bpy shim authoring fixes.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, CommandError};
use ba_spec::SpecRegistry;
use crate::support::shared_engine;
use serde_json::{Value, json};

struct Session<'a> {
    eng: &'a mut crate::support::NativeEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    cfg: BaConfig,
}

impl<'a> Session<'a> {
    fn new(eng: &'a mut crate::support::NativeEngine, name: &str) -> Self {
        let mut session = Self {
            eng,
            handlers: HandlerRegistry::new(),
            specs: SpecRegistry::load_all(),
            state: SessionState::new(name),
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
        self.ok("script.run", json!({"code": code, "detail": true}))["result"].clone()
    }
}

fn patch_corner_verts(bytes: &[u8], mesh_name: &str, patches: &[(usize, i32)]) -> Vec<u8> {
    let mut out = bytes.to_vec();
    let offsets = {
        let file = ba_blend::Blend::parse(&out).expect("parse blend");
        let id = file
            .ids("ME")
            .find(|id| id.id_name() == mesh_name)
            .expect("mesh id");
        let storage = id.field("attribute_storage").expect("attribute storage");
        let count = storage.int("dna_attributes_num") as usize;
        let mut found = None;
        for attr in storage.array("dna_attributes").take(count) {
            if attr.string("name") != ".corner_vert" {
                continue;
            }
            let array = attr.get(attr.ptr("data")).expect("attribute array");
            let values = array.ptr("data");
            let block = id.block(values).or_else(|| file.block(values)).expect("data block");
            found = Some(block.start);
            break;
        }
        found.expect("corner_vert attribute")
    };
    for &(index, value) in patches {
        let at = offsets + index * 4;
        out[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
    out
}

#[test]
fn degenerate_repeated_vertex_faces_open_evaluate_and_export() {
    shared_engine(|eng| {
        let dir = tempfile::tempdir().unwrap();
        let raw_path = dir.path().join("raw.blend");
        let bad_path = dir.path().join("degenerate.blend");
        let glb_path = dir.path().join("degenerate.glb");
        let mut s = Session::new(eng, "dev89-degenerate");
        s.script(r#"
            const me = D.meshes.new('BadMe');
            me.from_pydata(
                [[0,0,0],[1,0,0],[1,1,0],[0,1,0],[2,2,0]],
                [],
                [[0,1,2,3,4],[0,1,2]]
            );
            const tone = me.attributes.new('tone', 'FLOAT', 'CORNER');
            tone.data.foreach_set('value', new Float32Array([0,0.1,0.2,0.3,0.4,1,2,3]));
            const mask = me.attributes.new('mask', 'FLOAT', 'POINT');
            mask.data.foreach_set('value', new Float32Array([1,2,3,4,5]));
            const faceid = me.attributes.new('faceid', 'INT', 'FACE');
            faceid.data.foreach_set('value', new Int32Array([7,9]));
            const crease = me.attributes.new('crease', 'FLOAT', 'EDGE');
            crease.data.foreach_set('value', new Float32Array([0.1,0.2,0.3,0.4,0.5,0.6]));
            const uv = me.uv_layers.new({name: 'UVMap'});
            const uvs = new Float32Array(16);
            for (let i = 0; i < 16; i++) uvs[i] = i * 0.05;
            uv.data.foreach_set('uv', uvs);
            C.scene.collection.objects.link(D.objects.new('Bad', me));
            return true;
        "#);
        s.ok("session.save", json!({"path": raw_path.to_string_lossy()}));
        let bytes = std::fs::read(&raw_path).unwrap();
        let patched = patch_corner_verts(&bytes, "BadMe", &[(4, 1), (7, 0)]);
        std::fs::write(&bad_path, &patched).unwrap();

        // Preserve all stored corners and faces matching Blender 5.3 so
        // loops.length, loop_total, and foreach_get stay consistent.
        let file = ba_blend::Blend::parse(&patched).unwrap();
        let id = file.ids("ME").find(|id| id.id_name() == "BadMe").unwrap();
        let mesh = file.mesh(id.old()).unwrap();
        assert_eq!(mesh.face_verts(0), Some(&[0, 1, 2, 3, 1][..]));
        assert_eq!(mesh.face_verts(1), Some(&[0, 1, 0][..]));
        assert_eq!(mesh.face_count(), 2);
        assert_eq!(mesh.corner_verts.len(), 8);
        assert_eq!(mesh.edges.len(), 6);
        let (attrs, _) = file.generic_attributes(&mesh).unwrap();
        let tone = attrs.iter().find(|a| a.name == "tone").unwrap();
        assert_eq!(
            tone.values,
            ba_blend::mesh::AttributeValues::Float(vec![0.0, 0.1, 0.2, 0.3, 0.4, 1.0, 2.0, 3.0])
        );
        let mask = attrs.iter().find(|a| a.name == "mask").unwrap();
        assert_eq!(
            mask.values,
            ba_blend::mesh::AttributeValues::Float(vec![1.0, 2.0, 3.0, 4.0, 5.0])
        );
        let faceid = attrs.iter().find(|a| a.name == "faceid").unwrap();
        assert_eq!(faceid.values, ba_blend::mesh::AttributeValues::Int(vec![7, 9]));
        let crease = attrs.iter().find(|a| a.name == "crease").unwrap();
        assert_eq!(
            crease.values,
            ba_blend::mesh::AttributeValues::Float(vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        );
        assert_eq!(mesh.uvs.len(), 8);
        for (i, uv) in mesh.uvs.iter().enumerate() {
            assert!((uv[0] - (i * 2) as f32 * 0.05).abs() < 1e-6, "{uv:?}");
            assert!((uv[1] - (i * 2 + 1) as f32 * 0.05).abs() < 1e-6, "{uv:?}");
        }

        let mut s = Session::new(eng, "dev89-degenerate-open");
        s.ok("session.open", json!({"path": bad_path.to_string_lossy()}));
        let out = s.script(r#"
            const me = D.objects.get('Bad').data;
            const vertices = me.vertices.length;
            const edges = me.edges.length;
            const polygons = me.polygons.length;
            const loops = me.loops.length;
            const first = me.polygons[0].vertices;
            const firstTotal = me.polygons[0].loop_total;
            const totals = new Int32Array(polygons);
            me.polygons.foreach_get('loop_total', totals);
            const sumTotals = Array.from(totals).reduce((a, b) => a + b, 0);
            const loopVerts = new Int32Array(loops);
            me.loops.foreach_get('vertex_index', loopVerts);
            const uvCount = me.uv_layers.length;
            return [vertices, edges, polygons, loops, first, firstTotal, sumTotals, Array.from(loopVerts), uvCount];
        "#);
        assert_eq!(out[0], json!(5), "{out}");
        assert_eq!(out[1], json!(6), "{out}");
        assert_eq!(out[2], json!(2), "{out}");
        assert_eq!(out[3], json!(8), "{out}");
        assert_eq!(out[4], json!([0, 1, 2, 3, 1]), "{out}");
        assert_eq!(out[5], json!(5), "{out}");
        assert_eq!(out[6], json!(8), "{out}");
        assert_eq!(out[7], json!([0, 1, 2, 3, 1, 0, 1, 0]), "{out}");
        assert_eq!(out[8], json!(1), "{out}");
        s.ok(
            "export.glb",
            json!({"path": glb_path.to_string_lossy()}),
        );
        assert!(std::fs::metadata(&glb_path).unwrap().len() > 20);
    });
}

#[test]
fn errors_keep_their_full_context_chain() {
    let error = anyhow::anyhow!("inner cause").context("outer context");
    let shim = ba_core::dom::ShimError::from(error);
    assert_eq!(shim.message, "outer context: inner cause");
}

#[test]
fn new_from_object_copies_mesh_and_evaluated_geometry() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "dev89-new-from-object");
        let out = s.script(r#"
            const me = D.meshes.new('SourceMe');
            me.from_pydata(
                [[0,0,0],[1,0,0],[1,1,0],[0,1,0]],
                [],
                [[0,1,2,3]]
            );
            const uv = me.uv_layers.new({name: 'UVMap'});
            uv.data.foreach_set('uv', new Float32Array([0,0,1,0,1,1,0,1]));
            const col = me.color_attributes.new('Tint', 'FLOAT_COLOR', 'POINT');
            col.data.foreach_set('color', new Float32Array([1,0,0,1, 0,1,0,1, 0,0,1,1, 1,1,0,1]));
            const weight = me.attributes.new('weight', 'FLOAT', 'POINT');
            weight.data.foreach_set('value', new Float32Array([0.2,0.4,0.6,0.8]));
            const mask = me.attributes.new('mask', 'BOOLEAN', 'FACE');
            mask.data.foreach_set('value', new Uint8Array([1]));
            const ob = D.objects.new('Source', me);
            C.scene.collection.objects.link(ob);
            const copy = D.meshes.new_from_object(ob);
            const copyUv = new Float32Array(8);
            copy.uv_layers.active.data.foreach_get('uv', copyUv);
            const copyWeight = new Float32Array(4);
            copy.attributes.get('weight').data.foreach_get('value', copyWeight);
            const copyTint = new Float32Array(16);
            copy.color_attributes.get('Tint').data.foreach_get('color', copyTint);
            const copyMask = new Uint8Array(1);
            copy.attributes.get('mask').data.foreach_get('value', copyMask);

            bpy.ops.mesh.primitive_cube_add();
            const cube = C.object;
            cube.modifiers.new('Sub', 'SUBSURF');
            C.view_layer.update();
            const evaluated = D.meshes.new_from_object(cube.evaluated_get(C.evaluated_depsgraph_get()));
            return [
                copy.name.startsWith('SourceMe'), copy.vertices.length, copy.polygons.length,
                copy.edges.length, copy.uv_layers.length, Array.from(copyUv),
                Array.from(copyWeight), Array.from(copyTint).map((v) => Math.round(v * 10) / 10),
                Array.from(copyMask), evaluated.vertices.length, evaluated.polygons.length,
                evaluated.uv_layers.length,
            ];
        "#);
        assert_eq!(out[0], json!(true), "{out}");
        assert_eq!(out[1], json!(4), "{out}");
        assert_eq!(out[2], json!(1), "{out}");
        assert_eq!(out[3], json!(4), "{out}");
        assert_eq!(out[4], json!(1), "{out}");
        assert_eq!(out[5], json!([0, 0, 1, 0, 1, 1, 0, 1]), "{out}");
        for (actual, expected) in out[6]
            .as_array()
            .unwrap()
            .iter()
            .zip([0.2, 0.4, 0.6, 0.8])
        {
            assert!((actual.as_f64().unwrap() - expected).abs() < 1e-6, "{out}");
        }
        assert_eq!(out[7], json!([1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1, 1, 1, 0, 1]), "{out}");
        assert_eq!(out[8], json!([1]), "{out}");
        assert!(out[9].as_u64().unwrap() > 8, "{out}");
        assert!(out[10].as_u64().unwrap() > 6, "{out}");
        assert!(out[11].as_u64().unwrap() >= 1, "{out}");
    });
}

#[test]
fn hide_set_matrix_world_and_rotation_modes() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "dev89-matrix-world");
        let out = s.script(r#"
            const ob = D.objects.new('Mover', null);
            C.scene.collection.objects.link(ob);
            ob.hide_set(true);
            const hidden = [ob.hide_get(), ob.hide_viewport];
            ob.hide_set(false);
            const shown = [ob.hide_get(), ob.visible_get()];

            const m = Matrix.LocRotScale([1,2,3], Euler([0.3,0.5,0.7], 'XYZ'), [2,3,4]);
            ob.matrix_world = m;
            C.view_layer.update();
            const round = ob.matrix_world.toFlat().map((v) => Math.round(v * 1e4) / 1e4);
            const want = m.toFlat().map((v) => Math.round(v * 1e4) / 1e4);
            const location = ob.location.toArray();
            const scale = ob.scale.toArray();

            ob.matrix_world = [[0,-1,0,5],[1,0,0,6],[0,0,1,7],[0,0,0,1]];
            const rowsLoc = ob.location.toArray();
            const rowsRot = ob.rotation_euler.toArray().map((v) => Math.round(v * 1e4) / 1e4);

            ob.rotation_mode = 'ZYX';
            const zyx = Matrix.LocRotScale([2,3,4], Euler([0.2,0.3,0.4], 'ZYX'), [1,2,3]);
            ob.matrix_world = zyx;
            C.view_layer.update();
            const zyxOk = ob.matrix_world.toFlat().every((v, i) => Math.abs(v - zyx.toFlat()[i]) < 1e-4);

            ob.rotation_mode = 'QUATERNION';
            const qm = Matrix.LocRotScale([-1,2,0], Quaternion([0,0,1], Math.PI / 2), [1,1,1]);
            ob.matrix_world = qm;
            C.view_layer.update();
            const quatOk = ob.matrix_world.toFlat().every((v, i) => Math.abs(v - qm.toFlat()[i]) < 1e-4);
            const quat = ob.rotation_quaternion.toArray().map((v) => Math.round(v * 1e4) / 1e4);

            ob.rotation_mode = 'AXIS_ANGLE';
            ob.matrix_world = Matrix.LocRotScale([0,0,0], Quaternion([1,0,0], Math.PI / 2), [1,1,1]);
            const axisAngle = ob.rotation_axis_angle.toArray().map((v) => Math.round(v * 1e4) / 1e4);

            const parent = D.objects.new('Parent', null);
            C.scene.collection.objects.link(parent);
            parent.location = [5, 0, 0];
            parent.matrix_parent_inverse = Matrix.Identity(4).toFlat();
            const child = D.objects.new('Child', null);
            C.scene.collection.objects.link(child);
            child.parent = parent;
            C.view_layer.update();
            child.matrix_world = Matrix.Translation([7, 8, 9]);
            C.view_layer.update();
            const childLocal = child.location.toArray();
            const childWorld = child.matrix_world.to_translation().toArray();

            const mirrored = Matrix.LocRotScale([0,0,0], Quaternion([0,0,1], 0), [-2,3,4]);
            ob.rotation_mode = 'XYZ';
            ob.matrix_world = mirrored;
            C.view_layer.update();
            const mirroredOk = ob.matrix_world.toFlat().every((v, i) => Math.abs(v - mirrored.toFlat()[i]) < 1e-4);

            return { hidden, shown, round, want, location, scale, rowsLoc, rowsRot,
                     zyxOk, quatOk, quat, axisAngle, childLocal, childWorld, mirroredOk };
        "#);
        assert_eq!(out["hidden"], json!([true, true]), "{out}");
        assert_eq!(out["shown"], json!([false, true]), "{out}");
        assert_eq!(out["round"], out["want"], "{out}");
        for (actual, expected) in out["location"].as_array().unwrap().iter().zip([1.0, 2.0, 3.0]) {
            assert!((actual.as_f64().unwrap() - expected).abs() < 1e-5, "{out}");
        }
        for (actual, expected) in out["scale"].as_array().unwrap().iter().zip([2.0, 3.0, 4.0]) {
            assert!((actual.as_f64().unwrap() - expected).abs() < 1e-5, "{out}");
        }
        assert_eq!(out["rowsLoc"], json!([5, 6, 7]), "{out}");
        let half_pi_rounded = (std::f64::consts::FRAC_PI_2 * 10000.0).round() / 10000.0;
        assert_eq!(out["rowsRot"], json!([0, 0, half_pi_rounded]), "{out}");
        assert_eq!(out["zyxOk"], json!(true), "{out}");
        assert_eq!(out["quatOk"], json!(true), "{out}");
        assert_eq!(out["axisAngle"], json!([1, 0, 0, half_pi_rounded]), "{out}");
        assert_eq!(out["childLocal"], json!([2, 8, 9]), "{out}");
        assert_eq!(out["childWorld"], json!([7, 8, 9]), "{out}");
        assert_eq!(out["mirroredOk"], json!(true), "{out}");
    });
}

#[test]
fn generic_mesh_attributes_are_staged_for_cycles_shader_attributes() {
    shared_engine(|eng| {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("attr.blend");
        let mut s = Session::new(eng, "dev89-shader-attribute");
        s.script(r#"
            const me = D.meshes.new('AttrMe');
            me.from_pydata([[0,0,0],[1,0,0],[1,1,0],[0,1,0]], [], [[0,1,2,3]]);
            const thickness = me.attributes.new('thickness', 'FLOAT', 'POINT');
            thickness.data.foreach_set('value', new Float32Array([0.25, 0.25, 0.25, 0.25]));
            const m = D.materials.new('AttrMat');
            m.use_nodes = true;
            const nt = m.node_tree;
            nt.nodes.clear();
            const attr = nt.nodes.new('ShaderNodeAttribute');
            attr.attribute_name = 'thickness';
            const emission = nt.nodes.new('ShaderNodeEmission');
            const out = nt.nodes.new('ShaderNodeOutputMaterial');
            nt.links.new(attr.outputs.get('Color'), emission.inputs.get('Color'));
            nt.links.new(emission.outputs.get(0), out.inputs.get(0));
            const ob = D.objects.new('AttrObject', me);
            C.scene.collection.objects.link(ob);
            ob.data.materials.append(m);
            return [me.materials.length, attr.attribute_name, nt.nodes.length, m.name, ob.data.name];
        "#);
        s.ok("session.save", json!({"path": path.to_string_lossy()}));
        let mut s = Session::new(eng, "dev89-shader-attribute-open");
        s.ok("session.open", json!({"path": path.to_string_lossy()}));
        let snapshot = s.eng.evaluate_current().unwrap();
        let mut found = false;
        for slab in snapshot.slabs() {
            let bytes = slab.bytes();
            if !bytes.starts_with(b"BAATTR01") {
                continue;
            }
            if bytes
                .windows(b".cycles.attr.thickness".len())
                .any(|w| w == b".cycles.attr.thickness")
            {
                found = true;
                assert!(bytes.windows(4).any(|w| w == 0.25f32.to_le_bytes()));
            }
        }
        assert!(found, "generic attribute BAATTR01 asset was not staged");
    });
}

#[test]
fn byte_color_foreach_set_and_default_cycles_samples() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "dev89-bulk-color");
        let out = s.script(r#"
            const me = D.meshes.new('ColorMe');
            me.from_pydata([[0,0,0],[1,0,0],[0,1,0]], [], [[0,1,2]]);
            const col = me.color_attributes.new('Paint', 'BYTE_COLOR', 'POINT');
            col.data.foreach_set('color', new Float32Array([0.5,0.25,0.125,0.5, 1,1,1,1, 0,0,0,0]));
            const linear = new Float32Array(12);
            col.data.foreach_get('color', linear);
            const colored = me.color_attributes.get('Paint');
            colored.data.foreach_set('color_srgb', new Float32Array([0.5,0.5,0.5,1, 1,0,0,1, 0,1,0,1]));
            const again = new Float32Array(12);
            colored.data.foreach_get('color', again);
            const srgb = new Float32Array(12);
            colored.data.foreach_get('color_srgb', srgb);
            return [Array.from(linear).map((v) => Math.round(v * 1000) / 1000),
                    Array.from(again).map((v) => Math.round(v * 1000) / 1000),
                    C.scene.cycles.samples,
                    Array.from(srgb).map((v) => Math.round(v * 1000) / 1000)];
        "#);
        let linear: Vec<f64> = out[0].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        for (actual, expected) in linear.iter().zip([0.5, 0.25, 0.125, 0.5, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]) {
            assert!((actual - expected).abs() < 0.01, "{out}");
        }
        assert_eq!(out[2], json!(4096), "{out}");
        let srgb: Vec<f64> = out[3].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        for (actual, expected) in srgb.iter().zip([0.5, 0.5, 0.5, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]) {
            assert!((actual - expected).abs() < 0.01, "{out}");
        }
    });
}

#[test]
fn native_script_api_hide_matrix_world_and_primitive_uvs() {
    let dir = tempfile::tempdir().unwrap();
    let out = ba_native_script::execute(
        dir.path(),
        "script.run",
        &json!({"code": r#"
            bpy.ops.mesh.primitive_plane_add({});
            const ob = C.active_object;
            ob.hide_set(true);
            const hidden = ob.hide_get();
            ob.hide_set(false);
            ob.matrix_world = Matrix.Translation([2, 3, 4]);
            const location = ob.location.toArray();
            const data = ob.data.uv_layers.active.data;
            const uv = [];
            for (let i = 0; i < data.length; i++) uv.push(...data[i].uv.toArray());
            const planeLayers = ob.data.uv_layers.length;
            bpy.ops.mesh.primitive_grid_add({x_subdivisions: 2, y_subdivisions: 3});
            const grid = C.active_object.data;
            const gridData = grid.uv_layers.active.data;
            const gridUv = [];
            for (let i = 0; i < gridData.length; i++) gridUv.push(...gridData[i].uv.toArray());
            bpy.ops.mesh.primitive_plane_add({calc_uvs: false});
            const noUv = C.active_object.data.uv_layers.length;
            return [hidden, location, planeLayers, uv, gridUv, noUv];
        "#}),
    )
    .unwrap();
    let out = &out["result"];
    assert_eq!(out[0], json!(true), "{out}");
    assert_eq!(out[1], json!([2, 3, 4]), "{out}");
    assert_eq!(out[2], json!(1), "{out}");
    assert_eq!(out[3], json!([0, 0, 1, 0, 1, 1, 0, 1]), "{out}");
    let grid: Vec<f64> = out[4]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    assert!(!grid.is_empty(), "{out}");
    assert!(grid.iter().all(|v| *v >= 0.0 && *v <= 1.000001), "{out}");
    assert_eq!(out[5], json!(0), "{out}");
}

#[test]
fn primitives_create_default_uvmaps_unless_calc_uvs_is_false() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "dev89-primitive-uvs");
        let out = s.script(r#"
            const readUv = (me) => {
                const arr = new Float32Array(me.loops.length * 2);
                me.uv_layers.active.data.foreach_get('uv', arr);
                return Array.from(arr);
            };
            bpy.ops.mesh.primitive_plane_add();
            const plane = C.object.data;
            const planeUv = readUv(plane);
            bpy.ops.mesh.primitive_plane_add({calc_uvs: false});
            const noUv = C.object.data.uv_layers.length;
            bpy.ops.mesh.primitive_grid_add({x_subdivisions: 2, y_subdivisions: 3});
            const grid = C.object.data;
            const gridUv = readUv(grid);
            const gridLoops = grid.loops.length;
            const names = [];
            const inRange = [];
            for (const [op, kw] of [['primitive_cube_add', {}], ['primitive_uv_sphere_add', {segments: 8, ring_count: 4}],
                ['primitive_cylinder_add', {vertices: 6}], ['primitive_cone_add', {vertices: 6}],
                ['primitive_circle_add', {vertices: 5, fill_type: 'NGON'}], ['primitive_ico_sphere_add', {subdivisions: 1}],
                ['primitive_torus_add', {major_segments: 8, minor_segments: 4}], ['primitive_monkey_add', {}]]) {
                bpy.ops.mesh[op](kw);
                const me = C.object.data;
                names.push([op, me.uv_layers.length, me.uv_layers.keys()]);
                const arr = readUv(me);
                inRange.push(arr.length === me.loops.length * 2 && arr.every((v) => v >= 0 && v <= 1.000001));
            }
            return { planeUv, noUv, gridUv, gridLoops, names, inRange };
        "#);
        assert_eq!(out["planeUv"], json!([0, 0, 1, 0, 1, 1, 0, 1]), "{out}");
        assert_eq!(out["noUv"], json!(0), "{out}");
        assert_eq!(out["gridLoops"], json!(24), "{out}");
        let grid: Vec<f64> = out["gridUv"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        // First quad of a 2 by 3 grid, face corners bottom-left, bottom-right, top-right, top-left.
        let expected = [0.0, 0.0, 0.5, 0.0, 0.5, 1.0 / 3.0, 0.0, 1.0 / 3.0];
        for (a, b) in grid.iter().zip(expected) {
            assert!((a - b).abs() < 1e-5, "{out}");
        }
        let names = out["names"].as_array().unwrap();
        let range = out["inRange"].as_array().unwrap();
        for (entry, ok) in names.iter().zip(range) {
            assert_eq!(entry[1], json!(1), "{out}");
            assert_eq!(entry[2], json!(["UVMap"]), "{out}");
            assert_eq!(ok, &json!(true), "{out}");
        }
    });
}
