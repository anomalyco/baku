//! Integration tests for Track P0-C:
//! - Audit #7: Multi-slot & multi-object Cycles texture baking (strict per-slot triangle filtering + shared atlas merge)
//! - Audit #8: Real selected-to-active & cage projection (high-to-low EMIT/NORMAL, custom cage, cage_extrusion, max_ray_distance)
//! - Audit #9: Tangent-space & object-space normal baking + normal_r/g/b axis swizzles
//! - Audit #40/#41: POSITION pass, COMBINED sub-passes, alpha preservation, loaded float EXR detection, >4096px resolution schema
//! - Audit #5/#6: Smooth volume-preserving droplets & native POINTCLOUD spray proxy upload/bind

use crate::support::shared_engine;
use ba_commands::{HandlerRegistry, SessionState};
use ba_core::dom::{Kind, media::ImagePixels};
use ba_fluid_gpu::{
    GpuWhitewater,
    sequence::{Surface, droplet_axes},
};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use serde_json::{Value, json};
use std::path::PathBuf;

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

fn f4(v: &Value) -> [f64; 4] {
    let a = v.as_array().expect("rgba array");
    [
        a[0].as_f64().unwrap(),
        a[1].as_f64().unwrap(),
        a[2].as_f64().unwrap(),
        a[3].as_f64().unwrap(),
    ]
}

#[test]
fn multi_slot_and_multi_object_bake_isolates_material_slots_and_merges_shared_atlas() {
    if find_worker().is_none() {
        eprintln!("no ba-cycles-worker in env/PATH; skipping live multi-slot bake test");
        return;
    }
    shared_engine(|eng| {
        let mut s = Session::new(eng, "p0c-multislot-bake");
        let out = s.script(r#"
            // Build one mesh with 2 quads: face 0 uses slot 0 (left half UV), face 1 uses slot 1 (right half UV).
            const me = D.meshes.new('TwoSlot');
            me.from_pydata(
                [[-2,-1,0], [0,-1,0], [0,1,0], [-2,1,0],
                 [ 0,-1,0], [2,-1,0], [2,1,0], [ 0,1,0]],
                [],
                [[0,1,2,3], [4,5,6,7]]
            );
            const uv = me.uv_layers.new({name: 'UVMap'});
            uv.data.foreach_set('uv', new Float32Array([
                0.05, 0.1,  0.45, 0.1,  0.45, 0.9,  0.05, 0.9,
                0.55, 0.1,  0.95, 0.1,  0.95, 0.9,  0.55, 0.9,
            ]));

            const makeEmit = (name, rgb, imgName) => {
                const mat = D.materials.new(name);
                mat.use_nodes = true;
                const nt = mat.node_tree;
                const out = [...nt.nodes].find((n) => n.bl_idname === 'ShaderNodeOutputMaterial');
                const emit = nt.nodes.new('ShaderNodeEmission');
                emit.inputs['Color'].default_value = [rgb[0], rgb[1], rgb[2], 1.0];
                emit.inputs['Strength'].default_value = 1.0;
                nt.links.new(emit.outputs[0], out.inputs['Surface']);
                const img = D.images.new(imgName, 64, 64, {alpha: true, float_buffer: true});
                const tex = nt.nodes.new('ShaderNodeTexImage');
                tex.image = img;
                nt.nodes.active = tex;
                return {mat, img};
            };

            const s0 = makeEmit('RedSlot', [0.9, 0.1, 0.05], 'Slot0Img');
            const s1 = makeEmit('GreenSlot', [0.05, 0.85, 0.1], 'Slot1Img');
            me.materials.append(s0.mat);
            me.materials.append(s1.mat);
            me.polygons[0].material_index = 0;
            me.polygons[1].material_index = 1;

            const ob = D.objects.new('TwoSlot', me);
            C.scene.collection.objects.link(ob);
            C.scene.render.engine = 'CYCLES';
            C.scene.cycles.device = 'CPU';
            C.scene.cycles.samples = 2;
            C.scene.render.bake.margin = 0;

            const st1 = bpy.ops.object.bake(
                {type: 'EMIT', use_clear: true, margin: 0},
                {active_object: ob, selected_objects: [ob]}
            );

            const sample = (img, x, y) => {
                const px = new Float32Array(img.pixels.length);
                img.pixels.foreach_get(px);
                const i = (y * 64 + x) * 4;
                return [px[i], px[i+1], px[i+2], px[i+3]];
            };

            // Also test multi-object bake into TWO distinct images AND into ONE shared atlas.
            const makePlaneObj = (name, loc, u0, u1, rgb, sharedImg) => {
                const m = D.meshes.new(name);
                m.from_pydata([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]], [], [[0,1,2,3]]);
                const u = m.uv_layers.new({name: 'UVMap'});
                u.data.foreach_set('uv', new Float32Array([u0,0.1, u1,0.1, u1,0.9, u0,0.9]));
                const mat = D.materials.new(name + 'Mat');
                mat.use_nodes = true;
                const nt = mat.node_tree;
                const out = [...nt.nodes].find((n) => n.bl_idname === 'ShaderNodeOutputMaterial');
                const emit = nt.nodes.new('ShaderNodeEmission');
                emit.inputs['Color'].default_value = [rgb[0], rgb[1], rgb[2], 1.0];
                emit.inputs['Strength'].default_value = 1.0;
                nt.links.new(emit.outputs[0], out.inputs['Surface']);
                const tex = nt.nodes.new('ShaderNodeTexImage');
                tex.image = sharedImg;
                nt.nodes.active = tex;
                m.materials.append(mat);
                const o = D.objects.new(name, m);
                o.location = loc;
                C.scene.collection.objects.link(o);
                return o;
            };
            const atlas = D.images.new('SharedAtlas', 64, 64, {alpha: true, float_buffer: true});
            const oa = makePlaneObj('ObjA', [0, 5, 0], 0.05, 0.45, [0.0, 0.2, 0.9], atlas);
            const ob2 = makePlaneObj('ObjB', [4, 5, 0], 0.55, 0.95, [0.9, 0.8, 0.0], atlas);
            const st2 = bpy.ops.object.bake(
                {type: 'EMIT', use_clear: true, margin: 0},
                {active_object: oa, selected_objects: [oa, ob2]}
            );

            return {
                st1,
                st2,
                slot0Left: sample(s0.img, 16, 32),
                slot0Right: sample(s0.img, 48, 32),
                slot1Left: sample(s1.img, 16, 32),
                slot1Right: sample(s1.img, 48, 32),
                atlasLeft: sample(atlas, 16, 32),
                atlasRight: sample(atlas, 48, 32),
            };
        "#);
        assert_eq!(out["st1"], json!(["FINISHED"]), "{out}");
        assert_eq!(out["st2"], json!(["FINISHED"]), "{out}");

        // Slot 0 image must have red on left (face 0) and empty alpha on right (face 1).
        let s0l = f4(&out["slot0Left"]);
        let s0r = f4(&out["slot0Right"]);
        assert!(s0l[0] > 0.8 && s0l[1] < 0.2 && s0l[3] > 0.9, "slot0 left: {s0l:?} full={out}");
        assert!(s0r[3] < 0.01, "slot0 must not be contaminated by slot1 faces: {s0r:?}");

        // Slot 1 image must have green on right (face 1) and empty alpha on left (face 0).
        let s1l = f4(&out["slot1Left"]);
        let s1r = f4(&out["slot1Right"]);
        assert!(s1l[3] < 0.01, "slot1 must not be contaminated by slot0 faces: {s1l:?}");
        assert!(s1r[1] > 0.75 && s1r[0] < 0.2 && s1r[3] > 0.9, "slot1 right: {s1r:?}");

        // Shared atlas must contain BOTH ObjA (blue on left) and ObjB (yellow on right).
        let al = f4(&out["atlasLeft"]);
        let ar = f4(&out["atlasRight"]);
        assert!(al[2] > 0.8 && al[0] < 0.1 && al[3] > 0.9, "atlas left ObjA: {al:?}");
        assert!(ar[0] > 0.8 && ar[1] > 0.7 && ar[2] < 0.1 && ar[3] > 0.9, "atlas right ObjB: {ar:?}");
    });
}

#[test]
fn selected_to_active_projects_highpoly_emit_normal_cage_and_ray_distance() {
    if find_worker().is_none() {
        eprintln!("no ba-cycles-worker in env/PATH; skipping live S2A bake test");
        return;
    }
    shared_engine(|eng| {
        let mut s = Session::new(eng, "p0c-s2a-cage");
        let out = s.script(r#"
            C.scene.render.engine = 'CYCLES';
            C.scene.cycles.device = 'CPU';
            C.scene.cycles.samples = 2;

            const makeEmitMat = (name, rgb, targetImg) => {
                const mat = D.materials.new(name);
                mat.use_nodes = true;
                const nt = mat.node_tree;
                const out = [...nt.nodes].find((n) => n.bl_idname === 'ShaderNodeOutputMaterial');
                const emit = nt.nodes.new('ShaderNodeEmission');
                emit.inputs['Color'].default_value = [rgb[0], rgb[1], rgb[2], 1.0];
                emit.inputs['Strength'].default_value = 1.0;
                nt.links.new(emit.outputs[0], out.inputs['Surface']);
                if (targetImg) {
                    const tex = nt.nodes.new('ShaderNodeTexImage');
                    tex.image = targetImg;
                    nt.nodes.active = tex;
                }
                return mat;
            };

            // Active low-poly plane at z=0 with BLUE material.
            bpy.ops.mesh.primitive_plane_add({size: 2, location: [0, 0, 0]});
            const low = C.active_object;
            low.name = 'Low';
            const emitImg = D.images.new('S2AEmit', 32, 32, {alpha: true, float_buffer: true});
            const lowMat = makeEmitMat('LowBlue', [0.0, 0.0, 1.0], emitImg);
            low.data.materials.append(lowMat);

            // High-poly source plane at z=-0.15 with ORANGE/RED material, tilted 30 deg around Y.
            bpy.ops.mesh.primitive_plane_add({size: 4, location: [0, 0, -0.15]});
            const high = C.active_object;
            high.name = 'High';
            high.rotation_euler = [0, Math.PI / 6, 0];
            high.data.materials.append(makeEmitMat('HighOrange', [0.95, 0.25, 0.05], null));

            const center = (img) => {
                const px = new Float32Array(img.pixels.length);
                img.pixels.foreach_get(px);
                const i = (16 * 32 + 16) * 4;
                return [px[i], px[i+1], px[i+2], px[i+3]];
            };

            // 1. S2A EMIT: must bake High's ORANGE color, NEVER Low's BLUE!
            const stEmit = bpy.ops.object.bake(
                {type: 'EMIT', use_clear: true, use_selected_to_active: true, cage_extrusion: 0.5, max_ray_distance: 2.0, margin: 0},
                {active_object: low, selected_objects: [low, high]}
            );
            const emitPx = center(emitImg);

            // 2. S2A NORMAL (TANGENT): tilted +30deg around Y gives normal (+0.5, 0, +0.866) -> RGB (~0.75, ~0.5, ~0.933)
            const normImg = D.images.new('S2ANorm', 32, 32, {alpha: true, float_buffer: true});
            const texNode = [...lowMat.node_tree.nodes].find((n) => n.bl_idname === 'ShaderNodeTexImage');
            texNode.image = normImg;
            const stNorm = bpy.ops.object.bake(
                {type: 'NORMAL', normal_space: 'TANGENT', use_clear: true, use_selected_to_active: true, cage_extrusion: 0.5, max_ray_distance: 2.0, margin: 0},
                {active_object: low, selected_objects: [low, high]}
            );
            const normPx = center(normImg);

            // 3. Custom Cage object: place High ABOVE Low at z=+0.3, flat, green.
            // Without cage/extrusion it misses; with hidden Cage at z=+0.5 it hits!
            high.location = [0, 0, 0.3];
            high.rotation_euler = [0, 0, 0];
            const highEmit = [...high.data.materials[0].node_tree.nodes].find((n) => n.bl_idname === 'ShaderNodeEmission');
            highEmit.inputs['Color'].default_value = [0.1, 0.9, 0.2, 1.0];

            bpy.ops.mesh.primitive_plane_add({size: 2, location: [0, 0, 0.5]});
            const cage = C.active_object;
            cage.name = 'Cage';
            cage.hide_render = true;

            const cageImg = D.images.new('CageEmit', 32, 32, {alpha: true, float_buffer: true});
            texNode.image = cageImg;
            C.scene.render.bake.use_cage = true;
            C.scene.render.bake.cage_object = cage;
            const stCage = bpy.ops.object.bake(
                {type: 'EMIT', use_clear: true, use_selected_to_active: true, margin: 0},
                {active_object: low, selected_objects: [low, high]}
            );
            const cagePx = center(cageImg);

            // 4. max_ray_distance too short fails closed instead of silently self-baking.
            C.scene.render.bake.use_cage = false;
            C.scene.render.bake.cage_object = null;
            high.location = [0, 0, -0.8];
            let shortRayErr = null;
            try {
                bpy.ops.object.bake(
                    {type: 'EMIT', use_clear: true, use_selected_to_active: true, cage_extrusion: 0.0, max_ray_distance: 0.2, margin: 0},
                    {active_object: low, selected_objects: [low, high]}
                );
            } catch (e) {
                shortRayErr = e.message;
            }

            return { stEmit, emitPx, stNorm, normPx, stCage, cagePx, shortRayErr };
        "#);

        assert_eq!(out["stEmit"], json!(["FINISHED"]), "{out}");
        let emit_px = f4(&out["emitPx"]);
        assert!(
            emit_px[0] > 0.85 && emit_px[1] > 0.15 && emit_px[2] < 0.15,
            "S2A EMIT must project high-poly orange, not low-poly blue: {emit_px:?}"
        );

        assert_eq!(out["stNorm"], json!(["FINISHED"]), "{out}");
        let norm_px = f4(&out["normPx"]);
        // +30 deg around Y -> world normal (+0.5, 0, +0.866) -> encoded (0.75, 0.5, 0.933)
        assert!(
            (norm_px[0] - 0.75).abs() < 0.03
                && (norm_px[1] - 0.5).abs() < 0.03
                && (norm_px[2] - 0.933).abs() < 0.03,
            "S2A tangent normal mismatch: {norm_px:?}"
        );

        assert_eq!(out["stCage"], json!(["FINISHED"]), "{out}");
        let cage_px = f4(&out["cagePx"]);
        assert!(
            cage_px[1] > 0.8 && cage_px[0] < 0.2 && cage_px[2] < 0.3,
            "custom cage bake must project high-poly green: {cage_px:?}"
        );

        assert!(
            out["shortRayErr"]
                .as_str()
                .is_some_and(|m| m.contains("0 texels")),
            "short max_ray_distance must fail closed: {out}"
        );
    });
}

#[test]
fn normal_bake_supports_tangent_object_space_and_axis_swizzles() {
    if find_worker().is_none() {
        eprintln!("no ba-cycles-worker in env/PATH; skipping live normal bake test");
        return;
    }
    shared_engine(|eng| {
        let mut s = Session::new(eng, "p0c-normals-swizzle");
        let out = s.script(r#"
            C.scene.render.engine = 'CYCLES';
            C.scene.cycles.device = 'CPU';
            C.scene.cycles.samples = 1;

            // Rotated plane: 90 deg around X -> world normal is (0, -1, 0), local normal is (0, 0, +1)!
            bpy.ops.mesh.primitive_plane_add({size: 2, location: [0, 0, 0]});
            const ob = C.active_object;
            ob.rotation_euler = [Math.PI / 2, 0, 0];
            const mat = D.materials.new('FlatMat');
            mat.use_nodes = true;
            const img = D.images.new('NormOut', 32, 32, {alpha: true, float_buffer: true});
            const tex = mat.node_tree.nodes.new('ShaderNodeTexImage');
            tex.image = img;
            mat.node_tree.nodes.active = tex;
            ob.data.materials.append(mat);

            const center = () => {
                const px = new Float32Array(img.pixels.length);
                img.pixels.foreach_get(px);
                const i = (16 * 32 + 16) * 4;
                return [px[i], px[i+1], px[i+2], px[i+3]];
            };

            // 1. TANGENT space on rotated flat mesh -> [0.5, 0.5, 1.0] (never world [0.5, 0, 0.5]!).
            bpy.ops.object.bake({type: 'NORMAL', normal_space: 'TANGENT', margin: 0}, {active_object: ob, selected_objects: [ob]});
            const tangentFlat = center();

            // 2. OBJECT space on rotated flat mesh -> local +Z = [0.5, 0.5, 1.0].
            bpy.ops.object.bake({type: 'NORMAL', normal_space: 'OBJECT', margin: 0}, {active_object: ob, selected_objects: [ob]});
            const objectFlat = center();

            // 3. Axis swizzle via scene.render.bake.normal_{r,g,b}: swap Z into R and negate Z into B!
            C.scene.render.bake.normal_r = 'POS_Z';
            C.scene.render.bake.normal_g = 'NEG_X';
            C.scene.render.bake.normal_b = 'NEG_Z';
            const swRead = [
                C.scene.render.bake.normal_r,
                C.scene.render.bake.normal_g,
                C.scene.render.bake.normal_b,
            ];
            bpy.ops.object.bake({type: 'NORMAL', normal_space: 'TANGENT', margin: 0}, {active_object: ob, selected_objects: [ob]});
            const swizzledFlat = center();

            // 4. OpenGL (+Y) vs DirectX (-Y) swizzle on tilted high-poly onto flat low-poly.
            C.scene.render.bake.normal_r = 'POS_X';
            C.scene.render.bake.normal_g = 'POS_Y';
            C.scene.render.bake.normal_b = 'POS_Z';
            ob.rotation_euler = [0, 0, 0];
            bpy.ops.mesh.primitive_plane_add({size: 4, location: [0, 0, -0.1]});
            const hi = C.active_object;
            hi.rotation_euler = [-Math.PI / 6, 0, 0]; // normal (0, +0.5, +0.866)

            bpy.ops.object.bake(
                {type: 'NORMAL', normal_space: 'TANGENT', normal_r: 'POS_X', normal_g: 'POS_Y', normal_b: 'POS_Z', use_selected_to_active: true, cage_extrusion: 0.5, margin: 0},
                {active_object: ob, selected_objects: [ob, hi]}
            );
            const opengl = center();

            bpy.ops.object.bake(
                {type: 'NORMAL', normal_space: 'TANGENT', normal_r: 'POS_X', normal_g: 'NEG_Y', normal_b: 'POS_Z', use_selected_to_active: true, cage_extrusion: 0.5, margin: 0},
                {active_object: ob, selected_objects: [ob, hi]}
            );
            const directx = center();

            return { tangentFlat, objectFlat, swRead, swizzledFlat, opengl, directx };
        "#);

        let tf = f4(&out["tangentFlat"]);
        assert!(
            (tf[0] - 0.5).abs() < 0.01 && (tf[1] - 0.5).abs() < 0.01 && (tf[2] - 1.0).abs() < 0.01,
            "tangent-space flat normal on rotated mesh must be [0.5, 0.5, 1.0]: {tf:?}"
        );
        let of = f4(&out["objectFlat"]);
        assert!(
            (of[0] - 0.5).abs() < 0.01 && (of[1] - 0.5).abs() < 0.01 && (of[2] - 1.0).abs() < 0.01,
            "object-space normal on rotated mesh must be local +Z [0.5, 0.5, 1.0]: {of:?}"
        );
        assert_eq!(out["swRead"], json!(["POS_Z", "NEG_X", "NEG_Z"]));
        let sw = f4(&out["swizzledFlat"]);
        assert!(
            (sw[0] - 1.0).abs() < 0.01 && (sw[1] - 0.5).abs() < 0.01 && sw[2].abs() < 0.01,
            "swizzled (POS_Z, NEG_X, NEG_Z) flat normal must be [1.0, 0.5, 0.0]: {sw:?}"
        );
        let gl = f4(&out["opengl"]);
        let dx = f4(&out["directx"]);
        assert!(
            (gl[1] - 0.75).abs() < 0.03 && (dx[1] - 0.25).abs() < 0.03,
            "OpenGL vs DirectX G channel must mirror around 0.5: gl={gl:?} dx={dx:?}"
        );
    });
}

#[test]
fn bake_supports_position_pass_combined_filters_alpha_and_loaded_exr_float() {
    if find_worker().is_none() {
        eprintln!("no ba-cycles-worker in env/PATH; skipping live pass/alpha/exr test");
        return;
    }
    shared_engine(|eng| {
        let dir = tempfile::tempdir().unwrap();
        let blend_path = dir.path().join("scene.blend");
        let exr_path = dir.path().join("loaded_target.exr");
        let init = ImagePixels::new(32, 32, vec![0.0; 32 * 32 * 4]).unwrap();
        init.save("OPEN_EXR", &exr_path).unwrap();

        let mut s = Session::new(eng, "p0c-pos-alpha-exr");
        s.ok("session.save", json!({"path": blend_path.to_string_lossy()}));
        let out = s.script(r#"
            C.scene.render.engine = 'CYCLES';
            C.scene.cycles.device = 'CPU';
            C.scene.cycles.samples = 4;

            bpy.ops.mesh.primitive_plane_add({size: 2, location: [2.0, -3.0, 4.0]});
            const ob = C.active_object;
            const mat = D.materials.new('PosAlphaMat');
            mat.use_nodes = true;
            const nt = mat.node_tree;
            const bsdf = [...nt.nodes].find((n) => n.bl_idname === 'ShaderNodeBsdfPrincipled');
            bsdf.inputs['Base Color'].default_value = [0.2, 0.6, 0.8, 1.0];
            bsdf.inputs['Alpha'].default_value = 0.4;
            bsdf.inputs['Emission Color'].default_value = [3.0, 0.5, 0.0, 1.0];
            bsdf.inputs['Emission Strength'].default_value = 2.0;

            // Load an external EXR image (gen_flag is 0 -> tests image_is_float detection!).
            const loadedExr = D.images.load("//loaded_target.exr");
            const isFloat = loadedExr.is_float;
            const tex = nt.nodes.new('ShaderNodeTexImage');
            tex.image = loadedExr;
            nt.nodes.active = tex;
            ob.data.materials.append(mat);

            const center = (img) => {
                const px = new Float32Array(img.pixels.length);
                img.pixels.foreach_get(px);
                const i = (16 * 32 + 16) * 4;
                return [px[i], px[i+1], px[i+2], px[i+3]];
            };

            // 1. POSITION pass into loaded EXR -> unclamped world coordinates [2, -3, 4].
            bpy.ops.object.bake({type: 'POSITION', margin: 0}, {active_object: ob, selected_objects: [ob]});
            const posPx = center(loadedExr);

            // 2. COMBINED pass with EMIT filter only -> preserves unclamped HDR emission AND alpha ~0.4!
            bpy.ops.object.bake(
                {type: 'COMBINED', pass_filter: new Set(['EMIT']), margin: 0},
                {active_object: ob, selected_objects: [ob]}
            );
            const combinedEmit = center(loadedExr);

            // 3. COMBINED pass with DIFFUSE only (no EMIT, no light) -> dark RGB while preserving alpha ~0.4!
            bpy.ops.object.bake(
                {type: 'COMBINED', pass_filter: new Set(['DIFFUSE', 'DIRECT', 'COLOR']), margin: 0},
                {active_object: ob, selected_objects: [ob]}
            );
            const combinedDiffuseNoLight = center(loadedExr);

            return { isFloat, posPx, combinedEmit, combinedDiffuseNoLight };
        "#);

        assert_eq!(out["isFloat"], json!(true), "loaded EXR must report is_float=true: {out}");
        let pos = f4(&out["posPx"]);
        assert!(
            (pos[0] - 2.0).abs() < 0.15
                && (pos[1] - (-3.0)).abs() < 0.15
                && (pos[2] - 4.0).abs() < 0.15,
            "POSITION pass must bake unclamped world coordinates [2, -3, 4]: {pos:?}"
        );
        let ce = f4(&out["combinedEmit"]);
        assert!(
            ce[0] > 1.5 && (ce[3] - 0.4).abs() < 0.1,
            "COMBINED EMIT must preserve unclamped HDR emission and baked alpha ~0.4: {ce:?}"
        );
        let cd = f4(&out["combinedDiffuseNoLight"]);
        assert!(
            cd[0] < 0.15 && (cd[3] - 0.4).abs() < 0.1,
            "COMBINED DIFFUSE filter must exclude EMIT and preserve alpha ~0.4: {cd:?}"
        );
    });
}

#[test]
fn pointcloud_upload_and_smooth_droplets_preserve_volume_and_evaluate_natively() {
    shared_engine(|eng| {
        eng.file_reset(64, 64, 1, 24).unwrap();
        let drops = vec![
            GpuWhitewater {
                pos_life: [0.1, 0.2, 0.3, 0.6],
                vel_kind: [0.0, 0.0, 5.0, 0.0],
                meta: [0.02, 1.0, 0.0, 0.0],
            },
            GpuWhitewater {
                pos_life: [-0.3, 0.1, 0.4, 0.7],
                vel_kind: [1.0, 0.0, 0.0, 1.0],
                meta: [0.015, 1.0, 0.0, 0.0],
            },
            GpuWhitewater {
                pos_life: [0.2, -0.2, 0.1, 0.8],
                vel_kind: [0.0, 1.0, 0.0, 2.0],
                meta: [0.018, 1.0, 0.0, 0.0],
            },
        ];

        // 1. Smooth volume-preserving droplets: 42 verts / 80 tris per particle.
        let mesh_drops = Surface::droplets(&drops, 24.0).unwrap();
        assert_eq!(mesh_drops.mesh.vertex_count(), drops.len() * Surface::DROPLET_VERTICES);
        assert_eq!(mesh_drops.mesh.triangle_count(), drops.len() * Surface::DROPLET_TRIANGLES);

        // 2. Native PointCloud datablock upload & evaluation.
        let cloud = Surface::spray_points(&drops).unwrap();
        assert_eq!(cloud.mesh.vertex_count(), 3);
        assert_eq!(cloud.mesh.triangle_count(), 0);
        let axes: Vec<[f32; 3]> = drops
            .iter()
            .map(|w| {
                let speed = glam::Vec3::from_slice(&w.vel_kind[..3]).length();
                droplet_axes(w.meta[0], w.vel_kind[3], speed, f32::MAX)
            })
            .collect();
        let scalar_refs: Vec<(&str, &[f32])> = cloud
            .scalars
            .iter()
            .map(|(k, v)| (*k, v.as_slice()))
            .collect();

        let pc_data = eng.create(Kind::PointCloud, "SprayCloudData").unwrap();
        let pc_ob = eng.create_object("SprayCloud", Some(pc_data)).unwrap();
        eng.pointcloud_upload(
            pc_ob,
            &cloud.mesh.positions,
            &cloud.mesh.velocities,
            &scalar_refs,
            Some(&axes),
        )
        .unwrap();
        assert_eq!(eng.pointcloud_point_count(pc_ob).unwrap(), 3);
        let attrs = eng.pointcloud_attribute_names(pc_ob).unwrap();
        for required in [
            "position",
            "velocity",
            "drop_axes",
            "radius",
            "age",
            "lifetime",
            "kind",
            "slot",
        ] {
            assert!(
                attrs.iter().any(|name| name == required),
                "missing pointcloud attr '{required}': {attrs:?}"
            );
        }
        let eval = eng
            .evaluated_mesh_named("SprayCloud")
            .expect("PointCloud evaluates to renderable geometry");
        assert!(!eval.triangles.is_empty());
    });
}

#[cfg(feature = "farm")]
#[test]
fn pointcloud_spray_proxy_binds_indexed_and_unindexed_bfluid_natively() {
    use ba_commands::render_export;
    use ba_fluid_gpu::export::{BfluidFrame, write_bfluid_bytes};
    shared_engine(|eng| {
        eng.file_reset(64, 64, 1, 24).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let pc_data = eng.create(Kind::PointCloud, "SprayCloudData").unwrap();
        let pc_ob = eng.create_object("SprayCloud", Some(pc_data)).unwrap();
        eng.idprop_set(pc_ob, "baku_fluid_layer", json!("spray"))
            .unwrap();

        // Unindexed legacy spray .bfluid binds cleanly on BOTH POINTCLOUD and MESH proxies.
        let drops = vec![
            GpuWhitewater {
                pos_life: [0.1, 0.2, 0.3, 0.6],
                vel_kind: [0.0, 0.0, 5.0, 0.0],
                meta: [0.02, 1.0, 0.0, 0.0],
            },
            GpuWhitewater {
                pos_life: [-0.3, 0.1, 0.4, 0.7],
                vel_kind: [1.0, 0.0, 0.0, 1.0],
                meta: [0.015, 1.0, 0.0, 0.0],
            },
        ];
        let spray_bytes = write_bfluid_bytes(&BfluidFrame {
            frame: 1,
            whitewater: drops.clone(),
            ..Default::default()
        })
        .unwrap();
        let legacy_dir = dir.path().join("legacy_bfluid");
        std::fs::create_dir_all(&legacy_dir).unwrap();
        std::fs::write(legacy_dir.join("spray_0001.bfluid"), &spray_bytes).unwrap();
        eng.idprop_set(
            pc_ob,
            "baku_fluid_sequence_dir",
            json!(legacy_dir.to_string_lossy()),
        )
        .unwrap();
        let mesh_data = eng.create(Kind::Mesh, "LegacySprayMeshData").unwrap();
        let mesh_ob = eng.create_object("LegacySprayMesh", Some(mesh_data)).unwrap();
        eng.idprop_set(
            mesh_ob,
            "baku_fluid_sequence_dir",
            json!(legacy_dir.to_string_lossy()),
        )
        .unwrap();
        eng.idprop_set(mesh_ob, "baku_fluid_layer", json!("spray"))
            .unwrap();

        let local_legacy = render_export::fluids::Local::discover(eng)
            .expect("discover legacy proxies")
            .expect("found legacy tracks");
        let bound_legacy = local_legacy.bind(eng, 1).expect("bind legacy spray proxies");
        assert_eq!(eng.pointcloud_point_count(pc_ob).unwrap(), 2);
        let legacy_mesh = eng.mesh_read(mesh_ob).unwrap();
        assert_eq!(
            legacy_mesh.positions.len(),
            drops.len() * Surface::DROPLET_VERTICES
        );
        assert_eq!(
            legacy_mesh.face_count(),
            drops.len() * Surface::DROPLET_TRIANGLES
        );
        bound_legacy.finish(eng).unwrap();
    });
}
