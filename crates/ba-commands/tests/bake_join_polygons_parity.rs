//! Integration tests for mesh join, polygon float attributes, scene bake settings,
//! active vs render UV bake selection, repeated-vertex face consistency, writable
//! image generated_color, glTF multi-color & PBR extensions, and fast visual_diff.

use crate::support::shared_engine;
use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::time::Instant;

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

    fn call(
        &mut self,
        cmd: &str,
        params: Value,
    ) -> Result<Value, ba_protocol::CommandError> {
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

fn find_worker() -> Option<PathBuf> {
    for key in ["BA_CORE_CYCLES_WORKER", "BA_CYCLES_WORKER", "BA_CCL_WORKER"] {
        if let Some(path) = std::env::var_os(key).filter(|v| !v.is_empty()) {
            let path = PathBuf::from(path);
            if path.is_file() {
                return Some(path);
            }
        }
    }
    let name = format!("ba-cycles-worker{}", std::env::consts::EXE_SUFFIX);
    std::env::split_paths(&std::env::var_os("PATH")?)
        .filter(|dir| dir.is_absolute())
        .map(|dir| dir.join(&name))
        .find(|path| path.is_file())
}

fn glb_json(path: &Path) -> Value {
    let bytes = std::fs::read(path).expect("read glb");
    assert_eq!(&bytes[..4], b"glTF");
    let len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    serde_json::from_slice(&bytes[20..20 + len]).expect("parse glb json")
}

#[test]
fn object_join_merges_geometry_transforms_uvs_attributes_and_materials() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "parity-object-join");
        let out = s.script(r#"
            bpy.ops.mesh.primitive_plane_add({size: 2, location: [1, 0, 0]});
            const a = C.active_object;
            a.name = 'PlaneA';
            const m1 = D.materials.new('MatA');
            a.data.materials.append(m1);
            const colA = a.data.color_attributes.new('Tint', 'FLOAT_COLOR', 'POINT');
            for (let i = 0; i < colA.data.length; i++) colA.data[i].color = [1, 0, 0, 1];
            const wA = a.data.attributes.new('weight', 'FLOAT', 'POINT');
            wA.data.foreach_set('value', new Float32Array([1, 2, 3, 4]));

            bpy.ops.mesh.primitive_plane_add({size: 2, location: [5, 2, 0]});
            const b = C.active_object;
            b.name = 'PlaneB';
            const m2 = D.materials.new('MatB');
            b.data.materials.append(m2);
            const uv2 = b.data.uv_layers.new({name: 'Lightmap'});
            uv2.data.foreach_set('uv', new Float32Array([0.1, 0.1, 0.9, 0.1, 0.9, 0.9, 0.1, 0.9]));
            const fid = b.data.attributes.new('tag', 'INT', 'FACE');
            fid.data.foreach_set('value', new Int32Array([42]));

            const status = bpy.ops.object.join({}, {active_object: a, selected_objects: [a, b]});
            const me = a.data;
            const co = new Float32Array(me.vertices.length * 3);
            me.vertices.foreach_get('co', co);
            const matIdx = new Int32Array(me.polygons.length);
            me.polygons.foreach_get('material_index', matIdx);
            const lm = new Float32Array(me.loops.length * 2);
            me.uv_layers.get('Lightmap').data.foreach_get('uv', lm);
            const tint = new Float32Array(me.vertices.length * 4);
            me.color_attributes.get('Tint').data.foreach_get('color', tint);
            const tags = new Int32Array(me.polygons.length);
            me.attributes.get('tag').data.foreach_get('value', tags);

            // Also test default context join without explicit override.
            bpy.ops.mesh.primitive_plane_add({size: 2, location: [0, 6, 0]});
            const c = C.active_object;
            c.name = 'PlaneC';
            c.data.materials.append(m1);
            bpy.ops.object.select_all({action: 'DESELECT'});
            a.select_set(true);
            c.select_set(true);
            C.view_layer.objects.active = a;
            const status2 = bpy.ops.object.join();
            const matIdx2 = new Int32Array(a.data.polygons.length);
            a.data.polygons.foreach_get('material_index', matIdx2);

            // Non-mesh active object is rejected cleanly.
            bpy.ops.object.empty_add();
            const emp = C.active_object;
            let nonMeshErr = null;
            try { bpy.ops.object.join({}, {active_object: emp, selected_objects: [emp, a]}); }
            catch (e) { nonMeshErr = e.message; }

            return {
                status,
                status2,
                bGone: D.objects.get('PlaneB') === null,
                cGone: D.objects.get('PlaneC') === null,
                vertsAfter2: a.data.vertices.length,
                polysAfter2: a.data.polygons.length,
                // B vertex 0 local (-1,-1,0) at world (4,1,0) -> relative to A at (1,0,0) = (3,1,0)
                bVert0: [co[12], co[13], co[14]],
                matNames: Array.from(a.data.materials).map((m) => m.name),
                matIdx: Array.from(matIdx),
                matIdx2: Array.from(matIdx2),
                uvNames: a.data.uv_layers.keys(),
                lmFirstZero: lm[0] === 0 && lm[1] === 0,
                lmJoinedSet: Math.abs(lm[8] - 0.1) < 1e-5 && Math.abs(lm[10] - 0.9) < 1e-5,
                tintA: [tint[0], tint[1], tint[2], tint[3]],
                tintB: [tint[16], tint[17], tint[18], tint[19]],
                tags: Array.from(tags),
                nonMeshErr,
            };
        "#);
        assert_eq!(out["status"], json!(["FINISHED"]), "{out}");
        assert_eq!(out["status2"], json!(["FINISHED"]), "{out}");
        assert_eq!(out["bGone"], json!(true), "{out}");
        assert_eq!(out["cGone"], json!(true), "{out}");
        assert_eq!(out["vertsAfter2"], json!(12), "{out}");
        assert_eq!(out["polysAfter2"], json!(3), "{out}");
        let fvec = |v: &Value| -> Vec<f64> {
            v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
        };
        assert_eq!(fvec(&out["bVert0"]), vec![3.0, 1.0, 0.0], "{out}");
        assert_eq!(out["matNames"], json!(["MatA", "MatB"]), "{out}");
        assert_eq!(out["matIdx"], json!([0, 1]), "{out}");
        assert_eq!(out["matIdx2"], json!([0, 1, 0]), "{out}");
        assert_eq!(out["uvNames"], json!(["UVMap", "Lightmap"]), "{out}");
        assert_eq!(out["lmFirstZero"], json!(true), "{out}");
        assert_eq!(out["lmJoinedSet"], json!(true), "{out}");
        assert_eq!(fvec(&out["tintA"]), vec![1.0, 0.0, 0.0, 1.0], "{out}");
        assert_eq!(fvec(&out["tintB"]), vec![0.0, 0.0, 0.0, 0.0], "{out}");
        assert_eq!(out["tags"], json!([0, 42]), "{out}");
        assert!(
            out["nonMeshErr"]
                .as_str()
                .is_some_and(|m| m.contains("not a mesh")),
            "{out}"
        );
    });
}

#[test]
fn polygons_float_foreach_get_and_element_properties() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "parity-polygons-float");
        let out = s.script(r#"
            bpy.ops.mesh.primitive_plane_add({size: 2});
            const plane = C.active_object.data;
            const pn = new Float32Array(3);
            const pc = new Float32Array(3);
            const pa = new Float32Array(1);
            plane.polygons.foreach_get('normal', pn);
            plane.polygons.foreach_get('center', pc);
            plane.polygons.foreach_get('area', pa);
            const p0 = plane.polygons[0];

            bpy.ops.mesh.primitive_cube_add({size: 2});
            const cube = C.active_object.data;
            const n = cube.polygons.length;
            const cn = new Float32Array(n * 3);
            const cc = new Float32Array(n * 3);
            const ca = new Float32Array(n);
            const ci = new Int32Array(n);
            const ct = new Int32Array(n);
            cube.polygons.foreach_get('normal', cn);
            cube.polygons.foreach_get('center', cc);
            cube.polygons.foreach_get('area', ca);
            cube.polygons.foreach_get('index', ci);
            cube.polygons.foreach_get('loop_total', ct);
            return {
                planeNormal: Array.from(pn),
                planeCenter: Array.from(pc),
                planeArea: Array.from(pa),
                p0Normal: p0.normal.toArray(),
                p0Center: p0.center.toArray(),
                p0Area: p0.area,
                cubeAreas: Array.from(ca),
                cubeIndices: Array.from(ci),
                cubeTotals: Array.from(ct),
                cubeNormalLens: Array.from({length: n}, (_, i) => {
                    const x = cn[i*3], y = cn[i*3+1], z = cn[i*3+2];
                    return Math.round(Math.hypot(x, y, z) * 1000) / 1000;
                }),
                cubeCenterMaxAbs: Array.from({length: n}, (_, i) =>
                    Math.max(Math.abs(cc[i*3]), Math.abs(cc[i*3+1]), Math.abs(cc[i*3+2]))
                ),
            };
        "#);
        let fvec = |v: &Value| -> Vec<f64> {
            v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
        };
        assert_eq!(fvec(&out["planeNormal"]), vec![0.0, 0.0, 1.0], "{out}");
        assert_eq!(fvec(&out["planeCenter"]), vec![0.0, 0.0, 0.0], "{out}");
        assert_eq!(fvec(&out["planeArea"]), vec![4.0], "{out}");
        assert_eq!(fvec(&out["p0Normal"]), vec![0.0, 0.0, 1.0], "{out}");
        assert_eq!(fvec(&out["p0Center"]), vec![0.0, 0.0, 0.0], "{out}");
        assert_eq!(out["p0Area"].as_f64().unwrap(), 4.0, "{out}");
        assert_eq!(fvec(&out["cubeAreas"]), vec![4.0, 4.0, 4.0, 4.0, 4.0, 4.0], "{out}");
        assert_eq!(out["cubeIndices"], json!([0, 1, 2, 3, 4, 5]), "{out}");
        assert_eq!(out["cubeTotals"], json!([4, 4, 4, 4, 4, 4]), "{out}");
        assert_eq!(fvec(&out["cubeNormalLens"]), vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0], "{out}");
        assert_eq!(fvec(&out["cubeCenterMaxAbs"]), vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0], "{out}");
    });
}

#[test]
fn scene_render_bake_rna_and_image_generated_color_roundtrip() {
    shared_engine(|eng| {
        let dir = tempfile::tempdir().unwrap();
        let blend_path = dir.path().join("bake_rna.blend");
        let mut s = Session::new(eng, "parity-bake-rna");
        let before = s.script(r#"
            const b = C.scene.render.bake;
            const defaults = {
                margin: b.margin,
                margin_type: b.margin_type,
                use_pass_direct: b.use_pass_direct,
                use_pass_indirect: b.use_pass_indirect,
                use_pass_color: b.use_pass_color,
                use_pass_diffuse: b.use_pass_diffuse,
                use_pass_glossy: b.use_pass_glossy,
                use_pass_transmission: b.use_pass_transmission,
                use_pass_emit: b.use_pass_emit,
                use_clear: b.use_clear,
                use_selected_to_active: b.use_selected_to_active,
                cage_extrusion: b.cage_extrusion,
                max_ray_distance: b.max_ray_distance,
                normal_space: b.normal_space,
                target: b.target,
                uv_layer: b.uv_layer,
            };
            b.margin = 6;
            b.margin_type = 'EXTEND';
            b.use_pass_color = false;
            b.use_pass_glossy = false;
            b.use_clear = false;
            b.use_selected_to_active = true;
            b.cage_extrusion = 0.25;
            b.max_ray_distance = 1.5;
            b.normal_space = 'OBJECT';
            b.target = 'VERTEX_COLORS';
            b.uv_layer = 'Lightmap';

            const img = D.images.new('GenTest', 8, 8, {alpha: true});
            img.use_fake_user = true;
            img.generated_color = [0.25, 0.5, 0.75, 1.0];
            return {
                defaults,
                imgColor: Array.from(img.generated_color),
            };
        "#);
        assert_eq!(before["defaults"]["margin"], json!(16), "{before}");
        assert_eq!(before["defaults"]["margin_type"], json!("ADJACENT_FACES"), "{before}");
        assert_eq!(before["defaults"]["use_pass_direct"], json!(true), "{before}");
        assert_eq!(before["defaults"]["use_pass_indirect"], json!(true), "{before}");
        assert_eq!(before["defaults"]["use_pass_color"], json!(true), "{before}");
        assert_eq!(before["defaults"]["use_pass_diffuse"], json!(true), "{before}");
        assert_eq!(before["defaults"]["use_pass_glossy"], json!(true), "{before}");
        assert_eq!(before["defaults"]["use_pass_transmission"], json!(true), "{before}");
        assert_eq!(before["defaults"]["use_pass_emit"], json!(true), "{before}");
        assert_eq!(before["defaults"]["use_clear"], json!(true), "{before}");
        assert_eq!(before["defaults"]["use_selected_to_active"], json!(false), "{before}");
        assert_eq!(before["defaults"]["normal_space"], json!("TANGENT"), "{before}");
        assert_eq!(before["defaults"]["target"], json!("IMAGE_TEXTURES"), "{before}");
        assert_eq!(before["defaults"]["uv_layer"], json!(""), "{before}");
        let fvec = |v: &Value| -> Vec<f64> {
            v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
        };
        assert_eq!(fvec(&before["imgColor"]), vec![0.25, 0.5, 0.75, 1.0], "{before}");

        s.ok("session.save", json!({"path": blend_path.to_string_lossy()}));
        let mut s2 = Session::new(eng, "parity-bake-rna-reopen");
        s2.ok("session.open", json!({"path": blend_path.to_string_lossy()}));
        let after = s2.script(r#"
            const b = C.scene.render.bake;
            const img = D.images.get('GenTest');
            return {
                margin: b.margin,
                margin_type: b.margin_type,
                use_pass_direct: b.use_pass_direct,
                use_pass_indirect: b.use_pass_indirect,
                use_pass_color: b.use_pass_color,
                use_pass_glossy: b.use_pass_glossy,
                use_clear: b.use_clear,
                use_selected_to_active: b.use_selected_to_active,
                cage_extrusion: b.cage_extrusion,
                max_ray_distance: b.max_ray_distance,
                normal_space: b.normal_space,
                target: b.target,
                uv_layer: b.uv_layer,
                imgColor: Array.from(img.generated_color),
            };
        "#);
        assert_eq!(after["margin"], json!(6), "{after}");
        assert_eq!(after["margin_type"], json!("EXTEND"), "{after}");
        assert_eq!(after["use_pass_direct"], json!(true), "{after}");
        assert_eq!(after["use_pass_indirect"], json!(true), "{after}");
        assert_eq!(after["use_pass_color"], json!(false), "{after}");
        assert_eq!(after["use_pass_glossy"], json!(false), "{after}");
        assert_eq!(after["use_clear"], json!(false), "{after}");
        assert_eq!(after["use_selected_to_active"], json!(true), "{after}");
        assert_eq!(after["cage_extrusion"], json!(0.25), "{after}");
        assert_eq!(after["max_ray_distance"], json!(1.5), "{after}");
        assert_eq!(after["normal_space"], json!("OBJECT"), "{after}");
        assert_eq!(after["target"], json!("VERTEX_COLORS"), "{after}");
        assert_eq!(after["uv_layer"], json!("Lightmap"), "{after}");
        assert_eq!(fvec(&after["imgColor"]), vec![0.25, 0.5, 0.75, 1.0], "{after}");
    });
}

#[test]
fn gltf_exports_all_color_layers_and_pbr_extensions() {
    shared_engine(|eng| {
        let dir = tempfile::tempdir().unwrap();
        let glb_path = dir.path().join("pbr_ext.glb");
        let mut s = Session::new(eng, "parity-gltf-pbr");
        s.script(r#"
            const me = D.meshes.new('MeshExt');
            me.from_pydata([[0,0,0],[1,0,0],[1,1,0],[0,1,0]], [], [[0,1,2,3]]);
            me.uv_layers.new({name: 'UVMap'});
            const c0 = me.color_attributes.new('Col0', 'FLOAT_COLOR', 'POINT');
            const c1 = me.color_attributes.new('Col1', 'FLOAT_COLOR', 'CORNER');
            const c2 = me.color_attributes.new('Col2', 'BYTE_COLOR', 'POINT');
            for (let i = 0; i < c0.data.length; i++) c0.data[i].color = [1, 0, 0, 1];
            for (let i = 0; i < c1.data.length; i++) c1.data[i].color = [0, 1, 0, 1];
            for (let i = 0; i < c2.data.length; i++) c2.data[i].color = [0, 0, 1, 1];

            const mat = D.materials.new('ExtMat');
            mat.use_nodes = true;
            const nt = mat.node_tree;
            const bsdf = [...nt.nodes].find((n) => n.bl_idname === 'ShaderNodeBsdfPrincipled');
            bsdf.inputs['Coat Weight'].default_value = 0.7;
            bsdf.inputs['Coat Roughness'].default_value = 0.15;
            bsdf.inputs['Transmission Weight'].default_value = 0.85;
            bsdf.inputs['Sheen Weight'].default_value = 0.6;
            bsdf.inputs['Sheen Roughness'].default_value = 0.4;
            bsdf.inputs['Sheen Tint'].default_value = [1.0, 0.5, 0.25, 1.0];
            me.materials.append(mat);
            const ob = D.objects.new('MeshExt', me);
            C.scene.collection.objects.link(ob);
            return true;
        "#);
        let code = format!(
            "return await bpy.ops.export_scene.gltf({{filepath: {:?}, export_format: 'GLB', export_vertex_color: 'ACTIVE'}});",
            glb_path.to_string_lossy()
        );
        let status = s.script(&code);
        assert_eq!(status, json!(["FINISHED"]));

        let doc = glb_json(&glb_path);
        let attrs = &doc["meshes"][0]["primitives"][0]["attributes"];
        assert!(attrs["COLOR_0"].is_u64(), "missing COLOR_0: {attrs}");
        assert!(attrs["COLOR_1"].is_u64(), "missing COLOR_1: {attrs}");
        assert!(attrs["COLOR_2"].is_u64(), "missing COLOR_2: {attrs}");

        let mat = &doc["materials"][0];
        let exts = &mat["extensions"];
        let cc = &exts["KHR_materials_clearcoat"];
        assert!((cc["clearcoatFactor"].as_f64().unwrap() - 0.7).abs() < 1e-4, "{mat}");
        assert!((cc["clearcoatRoughnessFactor"].as_f64().unwrap() - 0.15).abs() < 1e-4, "{mat}");

        let tr = &exts["KHR_materials_transmission"];
        assert!((tr["transmissionFactor"].as_f64().unwrap() - 0.85).abs() < 1e-4, "{mat}");

        let sh = &exts["KHR_materials_sheen"];
        let sc = sh["sheenColorFactor"].as_array().expect("sheenColorFactor");
        assert!((sc[0].as_f64().unwrap() - 0.6).abs() < 1e-4, "{mat}");
        assert!((sc[1].as_f64().unwrap() - 0.3).abs() < 1e-4, "{mat}");
        assert!((sc[2].as_f64().unwrap() - 0.15).abs() < 1e-4, "{mat}");
        assert!((sh["sheenRoughnessFactor"].as_f64().unwrap() - 0.4).abs() < 1e-4, "{mat}");

        let used = doc["extensionsUsed"].as_array().expect("extensionsUsed");
        for ext in [
            "KHR_materials_clearcoat",
            "KHR_materials_transmission",
            "KHR_materials_sheen",
        ] {
            assert!(
                used.iter().any(|v| v.as_str() == Some(ext)),
                "extensionsUsed missing {ext}: {used:?}"
            );
        }
    });
}

#[test]
fn visual_diff_no_render_and_workbench_preset_are_subsecond() {
    shared_engine(|eng| {
        let dir = tempfile::tempdir().unwrap();
        let before = dir.path().join("before.blend");
        let after = dir.path().join("after.blend");
        let skipped_out = dir.path().join("should_not_exist.png");
        let wb_out = dir.path().join("workbench.png");

        let mut s = Session::new(eng, "parity-vdiff");
        s.script("bpy.ops.mesh.primitive_cube_add({size: 2, location: [0, 0, 0]}); return true;");
        s.ok("session.save", json!({"path": before.to_string_lossy()}));
        s.script("D.objects.get('Cube').location = [0.25, 0, 0]; return true;");
        s.ok("session.save", json!({"path": after.to_string_lossy()}));

        let t0 = Instant::now();
        let no_render = s.ok(
            "spatial.visual_diff",
            json!({
                "before": before.to_string_lossy(),
                "after": after.to_string_lossy(),
                "out": skipped_out.to_string_lossy(),
                "render": false
            }),
        );
        let elapsed_no_render = t0.elapsed().as_secs_f64();
        assert!(elapsed_no_render < 1.0, "render:false took {elapsed_no_render:.3}s");
        assert_eq!(no_render["identical"], json!(false), "{no_render}");
        assert_eq!(no_render["renderer"], json!("none"), "{no_render}");
        assert_eq!(no_render["rendered"], json!(false), "{no_render}");
        assert!(no_render["out_image"].is_null(), "{no_render}");
        assert_eq!(no_render["render_ms"], json!(0.0), "{no_render}");
        assert!(!skipped_out.exists(), "render:false must not write PNG");
        assert_eq!(no_render["moved_objects"].as_array().unwrap().len(), 1);

        let wb = s.ok(
            "spatial.visual_diff",
            json!({
                "before": before.to_string_lossy(),
                "after": after.to_string_lossy(),
                "out": wb_out.to_string_lossy(),
                "preset": "workbench",
                "views": ["3/4", "top"]
            }),
        );
        assert_eq!(wb["renderer"], json!("workbench"), "{wb}");
        assert_eq!(wb["rendered"], json!(true), "{wb}");
        assert!(wb_out.is_file(), "workbench preset must write PNG");
    });
}

#[test]
fn cycles_bake_respects_active_vs_render_uv_set_pass_filter_and_hdr_range() {
    let Some(worker) = find_worker() else {
        eprintln!("no ba-cycles-worker in env/PATH; skipping live Cycles bake assertion");
        return;
    };
    let _ = worker;
    shared_engine(|eng| {
        let mut s = Session::new(eng, "parity-bake-hdr-uv");
        let out = s.script(r#"
            bpy.ops.object.light_add({type: 'AREA', location: [0, 0, 1.5]});
            C.active_object.data.energy = 5000;
            C.active_object.data.size = 1.0;

            bpy.ops.mesh.primitive_plane_add({size: 4, location: [0, 0, 0]});
            const ob = C.active_object;
            const me = ob.data;
            const lm = me.uv_layers.new({name: 'Lightmap'});
            lm.data.foreach_set('uv', new Float32Array([0.05,0.05, 0.45,0.05, 0.45,0.45, 0.05,0.45]));
            // active_render stays on UVMap, while active becomes Lightmap!
            me.uv_layers.get('UVMap').active_render = true;
            me.uv_layers.active = lm;

            const mat = D.materials.new('MatHDR');
            mat.use_nodes = true;
            const nt = mat.node_tree;
            const bsdf = [...nt.nodes].find((n) => n.bl_idname === 'ShaderNodeBsdfPrincipled');
            bsdf.inputs['Base Color'].default_value = [0.2, 0.8, 0.1, 1.0];

            const img = D.images.new('LM_HDR', 64, 64, {alpha: true, float_buffer: true});
            const tex = nt.nodes.new('ShaderNodeTexImage');
            tex.image = img;
            nt.nodes.active = tex;
            me.materials.append(mat);

            C.scene.render.engine = 'CYCLES';
            C.scene.cycles.device = 'CPU';
            C.scene.cycles.samples = 8;
            C.scene.render.bake.margin = 4;

            // 1. Bake DIFFUSE with Set pass_filter (DIRECT + INDIRECT, no COLOR) and NO uv_layer override!
            const status = bpy.ops.object.bake({
                type: 'DIFFUSE',
                pass_filter: new Set(['DIRECT', 'INDIRECT']),
            }, {active_object: ob, selected_objects: [ob]});
            const px = new Float32Array(img.pixels.length);
            img.pixels.foreach_get(px);
            const at = (x, y) => {
                const i = (y * 64 + x) * 4;
                return [px[i], px[i+1], px[i+2], px[i+3]];
            };
            let maxR = 0;
            for (let i = 0; i < px.length; i += 4) if (px[i] > maxR) maxR = px[i];
            return {
                status,
                maxR,
                insideLM: at(16, 16),
                outsideLM: at(52, 52),
            };
        "#);
        assert_eq!(out["status"], json!(["FINISHED"]), "{out}");
        let max_r = out["maxR"].as_f64().unwrap();
        assert!(max_r > 50.0, "expected unclamped HDR peak > 50.0, got {max_r}: {out}");
        let inside = out["insideLM"].as_array().unwrap();
        let r = inside[0].as_f64().unwrap();
        let g = inside[1].as_f64().unwrap();
        let b = inside[2].as_f64().unwrap();
        assert!(r > 50.0 && (r - g).abs() / r < 0.05 && (r - b).abs() / r < 0.05,
            "expected neutral HDR irradiance without albedo tint inside Lightmap quadrant: {out}");
        let outside = out["outsideLM"].as_array().unwrap();
        assert_eq!(outside[3].as_f64().unwrap(), 0.0,
            "expected empty alpha outside Lightmap UV quadrant: {out}");
    });
}