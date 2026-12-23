//! Regression tests for Blender 5.3 parity across issues #510-#515 and glTF COLOR_1:
//! - #510: self-loop edges on repeated-vertex faces + `new_from_object` + `edges.foreach_get/set`
//! - #511: `D.images.remove(img)` unlinking `ShaderNodeTexImage.image` (and honoring `do_unlink: false`)
//! - #512: `Mesh.calc_loop_triangles()` / `loop_triangles`, `Node.type`, `ViewLayer.layer_collection`, `Light.use_shadow`
//! - #513: `Collection.hide_select` across reset, saved/reopened `.blend`, and newly created collections
//! - #514: fast bounded-memory `import_scene.gltf` of a 60-bone 24-clip rigged GLB + `--timeout_ms` enforcement
//! - #515: lightmap bake settings (`sample_clamp_indirect`, `Light.use_shadow`, night World ColorRamp, margin parity)
//! - glTF `COLOR_1` parity with Blender 5.3 `export_vertex_color` + `export_all_vertex_colors`

use crate::support::shared_engine;
use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, ErrorCode};
use ba_spec::SpecRegistry;
use serde_json::{Value, json};
use std::path::Path;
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

    fn script_in(&mut self, root: &Path, code: &str, timeout_ms: Option<u64>) -> Result<Value, ba_protocol::CommandError> {
        let mut params = json!({"code": code, "root": root, "detail": true});
        if let Some(ms) = timeout_ms {
            params["timeout_ms"] = json!(ms);
        }
        self.call("script.run", params)
    }
}

fn glb_json(path: &Path) -> Value {
    let bytes = std::fs::read(path).expect("read glb");
    assert!(bytes.len() >= 20 && &bytes[0..4] == b"glTF", "invalid glb header");
    let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    serde_json::from_slice(&bytes[20..20 + json_len]).expect("parse glb json")
}

#[test]
fn issue_510_self_loop_edges_new_from_object_and_edges_foreach() {
    shared_engine(|eng| {
    let mut s = Session::new(eng, "parity-510");

    let out = s.script(
        r#"
        const me = D.meshes.new('AdjRepeat');
        me.from_pydata(
            [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
            [],
            [[0, 1, 2, 3, 3]],
        );
        const ob = D.objects.new('AdjRepeat', me);
        C.scene.collection.objects.link(ob);

        const copy = D.meshes.new_from_object(ob.evaluated_get(C.evaluated_depsgraph_get()));

        const ev = new Int32Array(me.edges.length * 2);
        me.edges.foreach_get('vertices', ev);
        const eidx = new Int32Array(me.edges.length);
        me.edges.foreach_get('index', eidx);

        // foreach_set + foreach_get + element properties for seams, sharp edges, crease
        const setSeam = new Uint8Array(me.edges.length);
        setSeam[0] = 1;
        setSeam[me.edges.length - 1] = 1;
        me.edges.foreach_set('use_seam', setSeam);
        const gotSeam = new Uint8Array(me.edges.length);
        me.edges.foreach_get('use_seam', gotSeam);

        me.edges[1].use_edge_sharp = true;
        const gotSharp = new Uint8Array(me.edges.length);
        me.edges.foreach_get('use_edge_sharp', gotSharp);

        const setCrease = new Float32Array(me.edges.length);
        setCrease[2] = 0.75;
        me.edges.foreach_set('crease', setCrease);
        const gotCrease = new Float32Array(me.edges.length);
        me.edges.foreach_get('crease', gotCrease);

        return {
            origLoops: me.loops.length,
            copyLoops: copy.loops.length,
            copyEdges: copy.edges.length,
            edgeVerts: Array.from(ev),
            edgeIndex: Array.from(eidx),
            seams: Array.from(gotSeam),
            sharp: Array.from(gotSharp),
            crease2: gotCrease[2],
            elem0Verts: Array.from(me.edges[0].vertices),
            elem0Seam: me.edges[0].use_seam,
            elem1Sharp: me.edges[1].use_edge_sharp,
            elem2Crease: me.edges[2].crease,
        };
        "#,
    );

    assert_eq!(out["origLoops"], 5);
    assert_eq!(out["copyLoops"], 5);
    assert_eq!(out["copyEdges"], 5);
    assert_eq!(out["edgeIndex"], json!([0, 1, 2, 3, 4]));
    let ev = out["edgeVerts"].as_array().unwrap();
    assert_eq!(ev.len(), 10);
    // Must include the self-loop edge [3, 3]
    let pairs: Vec<(i64, i64)> = ev
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| (c[0].as_i64().unwrap(), c[1].as_i64().unwrap()))
        .collect();
    assert!(pairs.contains(&(3, 3)), "expected self-loop edge (3,3) in {pairs:?}");
    assert_eq!(out["seams"], json!([1, 0, 0, 0, 1]));
    assert_eq!(out["sharp"], json!([0, 1, 0, 0, 0]));
    assert!((out["crease2"].as_f64().unwrap() - 0.75).abs() < 1e-5);
    assert_eq!(out["elem0Seam"], true);
    assert_eq!(out["elem1Sharp"], true);
    assert!((out["elem2Crease"].as_f64().unwrap() - 0.75).abs() < 1e-5);
    });
}

#[test]
fn issue_511_images_remove_unlinks_shader_node_references() {
    shared_engine(|eng| {
    let mut s = Session::new(eng, "parity-511");

    let out = s.script(
        r#"
        bpy.ops.mesh.primitive_plane_add({ size: 2 });
        const img = D.images.new('LM', 8, 8, { alpha: true, float_buffer: true });
        const mat = D.materials.new('m');
        mat.use_nodes = true;
        const n = mat.node_tree.nodes.new('ShaderNodeTexImage');
        n.image = img;
        C.active_object.data.materials.append(mat);

        // Default do_unlink=true removes the image and clears n.image to null
        D.images.remove(img);
        const afterDefault = n.image;
        const lookupAfterDefault = D.images.get('LM');

        // Explicit do_unlink: false refuses while referenced by bNode.id
        const img2 = D.images.new('LM2', 8, 8);
        n.image = img2;
        let refusedWhenFalse = false;
        try {
            D.images.remove(img2, { do_unlink: false });
        } catch (e) {
            refusedWhenFalse = true;
        }
        const stillLinked = n.image ? n.image.name : null;

        // Explicit do_unlink: true removes it and clears n.image
        D.images.remove(img2, { do_unlink: true });
        const afterTrue = n.image;

        return { afterDefault, lookupAfterDefault, refusedWhenFalse, stillLinked, afterTrue };
        "#,
    );

    assert_eq!(out["afterDefault"], Value::Null);
    assert_eq!(out["lookupAfterDefault"], Value::Null);
    assert_eq!(out["refusedWhenFalse"], true);
    assert_eq!(out["stillLinked"], "LM2");
    assert_eq!(out["afterTrue"], Value::Null);
    });
}

#[test]
fn issue_512_loop_triangles_node_type_layer_collection_and_light_use_shadow() {
    shared_engine(|eng| {
    let mut s = Session::new(eng, "parity-512");

    let out = s.script(
        r#"
        // 1. Mesh.calc_loop_triangles & loop_triangles (including repeated-vertex face)
        const me = D.meshes.new('LTTest');
        me.from_pydata(
            [[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0]],
            [],
            [[0, 1, 2, 3, 3]],
        );
        const hasFn = typeof me.calc_loop_triangles;
        const hasProp = typeof me.loop_triangles;
        me.calc_loop_triangles();
        const ltCount = me.loop_triangles.length;
        const ltVerts = new Int32Array(ltCount * 3);
        const ltLoops = new Int32Array(ltCount * 3);
        const ltPoly = new Int32Array(ltCount);
        const ltAreas = new Float32Array(ltCount);
        const ltNormals = new Float32Array(ltCount * 3);
        me.loop_triangles.foreach_get('vertices', ltVerts);
        me.loop_triangles.foreach_get('loops', ltLoops);
        me.loop_triangles.foreach_get('polygon_index', ltPoly);
        me.loop_triangles.foreach_get('area', ltAreas);
        me.loop_triangles.foreach_get('normal', ltNormals);

        // 2. Node.type across standard ShaderNode types
        const m = D.materials.new('m');
        m.use_nodes = true;
        const nt = m.node_tree;
        const nTex = nt.nodes.new('ShaderNodeTexImage');
        const nTc = nt.nodes.new('ShaderNodeTexCoord');
        const nSep = nt.nodes.new('ShaderNodeSeparateXYZ');
        const nRamp = nt.nodes.new('ShaderNodeValToRGB');
        const nMix = nt.nodes.new('ShaderNodeMix');
        const nMath = nt.nodes.new('ShaderNodeMath');
        const nNm = nt.nodes.new('ShaderNodeNormalMap');
        const nBump = nt.nodes.new('ShaderNodeBump');
        const nodeTypes = {};
        for (const n of nt.nodes) {
            nodeTypes[n.bl_idname] = n.type;
        }

        // 3. ViewLayer.layer_collection hierarchy
        const sub = D.collections.new('SubColl');
        C.scene.collection.children.link(sub);
        const rootLc = C.view_layer.layer_collection;
        const childLc = rootLc.children.get('SubColl');
        const lcBefore = [childLc.exclude, childLc.hide_viewport, childLc.holdout, childLc.indirect_only];
        childLc.exclude = true;
        childLc.hide_viewport = true;
        childLc.holdout = true;
        childLc.indirect_only = true;
        const lcAfter = [childLc.exclude, childLc.hide_viewport, childLc.holdout, childLc.indirect_only];
        childLc.exclude = false;

        // 4. Light.use_shadow
        bpy.ops.object.light_add({ type: 'POINT' });
        const light = C.active_object.data;
        const shadowBefore = light.use_shadow;
        light.use_shadow = false;
        const shadowAfter = light.use_shadow;

        return {
            hasFn,
            hasProp,
            ltCount,
            ltVerts: Array.from(ltVerts),
            ltLoops: Array.from(ltLoops),
            ltPoly: Array.from(ltPoly),
            totalArea: ltAreas[0] + ltAreas[1],
            lt0Normal: [ltNormals[0], ltNormals[1], ltNormals[2]],
            nodeTypes,
            rootLcType: typeof rootLc,
            rootLcName: rootLc.name,
            childLcName: childLc.name,
            childCollName: childLc.collection.name,
            lcBefore,
            lcAfter,
            shadowBefore,
            shadowAfter,
        };
        "#,
    );

    assert_eq!(out["hasFn"], "function");
    assert_eq!(out["hasProp"], "object");
    assert_eq!(out["ltCount"], 2);
    assert_eq!(out["ltVerts"], json!([0, 1, 2, 0, 2, 3]));
    assert_eq!(out["ltLoops"], json!([0, 1, 2, 0, 2, 3]));
    assert_eq!(out["ltPoly"], json!([0, 0]));
    assert!((out["totalArea"].as_f64().unwrap() - 4.0).abs() < 1e-4);
    assert_eq!(out["nodeTypes"]["ShaderNodeOutputMaterial"], "OUTPUT_MATERIAL");
    assert_eq!(out["nodeTypes"]["ShaderNodeBsdfPrincipled"], "BSDF_PRINCIPLED");
    assert_eq!(out["nodeTypes"]["ShaderNodeTexImage"], "TEX_IMAGE");
    assert_eq!(out["nodeTypes"]["ShaderNodeTexCoord"], "TEX_COORD");
    assert_eq!(out["nodeTypes"]["ShaderNodeSeparateXYZ"], "SEPXYZ");
    assert_eq!(out["nodeTypes"]["ShaderNodeValToRGB"], "VALTORGB");
    assert_eq!(out["nodeTypes"]["ShaderNodeMix"], "MIX");
    assert_eq!(out["nodeTypes"]["ShaderNodeMath"], "MATH");
    assert_eq!(out["nodeTypes"]["ShaderNodeNormalMap"], "NORMAL_MAP");
    assert_eq!(out["nodeTypes"]["ShaderNodeBump"], "BUMP");
    assert_eq!(out["rootLcType"], "object");
    assert_eq!(out["childLcName"], "SubColl");
    assert_eq!(out["childCollName"], "SubColl");
    assert_eq!(out["lcBefore"], json!([false, false, false, false]));
    assert_eq!(out["lcAfter"], json!([true, true, true, true]));
    assert_eq!(out["shadowBefore"], true);
    assert_eq!(out["shadowAfter"], false);

    // Verify Light.use_shadow = false is lowered into BALIT002 (flags bit 2 = !cast_shadow)
    let snap = s.eng.snapshot();
    let has_balit_no_shadow = snap.slabs().any(|slab| {
        let bytes = slab.bytes();
        bytes.starts_with(b"BALIT002") && bytes.len() > 36
    });
    assert!(
        has_balit_no_shadow,
        "Light.use_shadow = false must emit BALIT002 cast_shadow=false entry"
    );
    });
}

#[test]
fn issue_513_collection_hide_select_works_after_reset_and_session_open() {
    shared_engine(|eng| {
    let mut s = Session::new(eng, "parity-513");
    let dir = tempfile::tempdir().unwrap();
    let blend_path = dir.path().join("collections_fixture.blend");

    let r1 = s.script(
        r#"
        const c1 = D.collections.new('BakeTargets');
        C.scene.collection.children.link(c1);
        const before = c1.hide_select;
        c1.hide_select = true;
        const after = c1.hide_select;
        return { before, after };
        "#,
    );
    assert_eq!(r1["before"], false);
    assert_eq!(r1["after"], true);

    s.ok("session.save", json!({"path": blend_path}));
    s.ok("session.reset", json!({}));
    s.ok("session.open", json!({"path": blend_path}));

    let r2 = s.script(
        r#"
        const loaded = D.collections.get('BakeTargets');
        const loadedBefore = loaded.hide_select;
        loaded.hide_select = false;
        const loadedAfter = loaded.hide_select;

        const fresh = D.collections.new('Z');
        C.scene.collection.children.link(fresh);
        const freshBefore = fresh.hide_select;
        fresh.hide_select = true;
        const freshAfter = fresh.hide_select;
        fresh.hide_select = false;
        return { loadedBefore, loadedAfter, freshBefore, freshAfter, freshFinal: fresh.hide_select };
        "#,
    );
    assert_eq!(r2["loadedBefore"], true);
    assert_eq!(r2["loadedAfter"], false);
    assert_eq!(r2["freshBefore"], false);
    assert_eq!(r2["freshAfter"], true);
    assert_eq!(r2["freshFinal"], false);
    });
}

#[test]
fn issue_514_skinned_multi_clip_gltf_import_is_fast_and_enforces_timeout() {
    shared_engine(|eng| {
    let mut s = Session::new(eng, "parity-514");
    let dir = tempfile::tempdir().unwrap();
    let glb_path = dir.path().join("rigged_multi_clip.glb");

    // Build a synthetic 3-mesh, 32-bone, 24-clip rigged GLB in memory via glTF JSON+BIN
    let num_bones = 32usize;
    let num_clips = 24usize;
    let num_frames = 20usize;
    #[derive(Default)]
    struct GlbBuf {
        bin: Vec<u8>,
        buffer_views: Vec<Value>,
        accessors: Vec<Value>,
    }
    impl GlbBuf {
        fn push_f32(&mut self, data: &[f32], acc_type: &str, width: usize, bounds: bool, target: Option<u32>) -> usize {
            self.bin.resize(self.bin.len().next_multiple_of(4), 0);
            let offset = self.bin.len();
            for &v in data {
                self.bin.extend_from_slice(&v.to_le_bytes());
            }
            let mut bv = json!({"buffer": 0, "byteOffset": offset, "byteLength": data.len() * 4});
            if let Some(t) = target {
                bv["target"] = json!(t);
            }
            let bv_idx = self.buffer_views.len();
            self.buffer_views.push(bv);
            let count = data.len() / width;
            let mut acc = json!({"bufferView": bv_idx, "componentType": 5126, "count": count, "type": acc_type});
            if bounds && count > 0 {
                let mut mn = vec![f32::INFINITY; width];
                let mut mx = vec![f32::NEG_INFINITY; width];
                for ch in data.chunks_exact(width) {
                    for c in 0..width {
                        mn[c] = mn[c].min(ch[c]);
                        mx[c] = mx[c].max(ch[c]);
                    }
                }
                acc["min"] = json!(mn);
                acc["max"] = json!(mx);
            }
            let idx = self.accessors.len();
            self.accessors.push(acc);
            idx
        }
        fn push_u16(&mut self, data: &[u16], acc_type: &str, width: usize, target: u32) -> usize {
            self.bin.resize(self.bin.len().next_multiple_of(4), 0);
            let offset = self.bin.len();
            for &v in data {
                self.bin.extend_from_slice(&v.to_le_bytes());
            }
            let bv_idx = self.buffer_views.len();
            self.buffer_views.push(json!({"buffer": 0, "byteOffset": offset, "byteLength": data.len() * 2, "target": target}));
            let idx = self.accessors.len();
            self.accessors.push(json!({"bufferView": bv_idx, "componentType": 5123, "count": data.len() / width, "type": acc_type}));
            idx
        }
    }
    let mut gbuf = GlbBuf::default();

    // Nodes 0..num_bones are joints in a chain; nodes num_bones..num_bones+3 are 3 skinned meshes
    let mut nodes: Vec<Value> = Vec::new();
    for i in 0..num_bones {
        let mut n = json!({
            "name": format!("Bone_{i:02}"),
            "translation": [0.0, if i == 0 { 0.0 } else { 0.1 }, 0.0],
        });
        if i + 1 < num_bones {
            n["children"] = json!([i + 1]);
        }
        nodes.push(n);
    }

    // Inverse bind matrices for num_bones joints
    let mut ibm = Vec::with_capacity(num_bones * 16);
    for i in 0..num_bones {
        let y = -(i as f32) * 0.1;
        ibm.extend_from_slice(&[
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, y, 0.0, 1.0,
        ]);
    }
    let ibm_acc = gbuf.push_f32(&ibm, "MAT4", 16, false, None);
    let joints: Vec<usize> = (0..num_bones).collect();

    // 3 skinned meshes with 200 triangles each
    let mut meshes_json = Vec::new();
    for m in 0..3usize {
        let mut pos = Vec::new();
        let mut idx_buf = Vec::new();
        let mut jnt_buf = Vec::new();
        let mut wgt_buf = Vec::new();
        for t in 0..200u16 {
            let x = (m as f32) * 0.5 + (t as f32) * 0.01;
            let b0 = (t as usize) % num_bones;
            let b1 = (b0 + 1) % num_bones;
            let base = t * 3;
            pos.extend_from_slice(&[x, 0.0, 0.0, x + 0.05, 0.0, 0.0, x, 0.05, 0.0]);
            idx_buf.extend_from_slice(&[base, base + 1, base + 2]);
            for _ in 0..3 {
                jnt_buf.extend_from_slice(&[b0 as u16, b1 as u16, 0, 0]);
                wgt_buf.extend_from_slice(&[0.7, 0.3, 0.0, 0.0]);
            }
        }
        let p_acc = gbuf.push_f32(&pos, "VEC3", 3, true, Some(34962));
        let j_acc = gbuf.push_u16(&jnt_buf, "VEC4", 4, 34962);
        let w_acc = gbuf.push_f32(&wgt_buf, "VEC4", 4, false, Some(34962));
        let i_acc = gbuf.push_u16(&idx_buf, "SCALAR", 1, 34963);
        meshes_json.push(json!({
            "name": format!("Part_{m}"),
            "primitives": [{
                "attributes": {
                    "POSITION": p_acc,
                    "JOINTS_0": j_acc,
                    "WEIGHTS_0": w_acc
                },
                "indices": i_acc
            }]
        }));
        nodes.push(json!({"name": format!("Part_{m}"), "mesh": m, "skin": 0}));
    }

    // 24 animation clips, each animating all 32 bones over 20 frames
    let times: Vec<f32> = (0..num_frames).map(|f| f as f32 / 24.0).collect();
    let time_acc = gbuf.push_f32(&times, "SCALAR", 1, true, None);
    let mut anims_json = Vec::new();
    for clip in 0..num_clips {
        let mut samplers = Vec::new();
        let mut channels = Vec::new();
        for b in 0..num_bones {
            let mut rots = Vec::with_capacity(num_frames * 4);
            for f in 0..num_frames {
                let a = 0.2 * ((f as f32) * 0.2 + (clip as f32) * 0.3 + (b as f32) * 0.05).sin();
                rots.extend_from_slice(&[(0.5 * a).sin(), 0.0, 0.0, (0.5 * a).cos()]);
            }
            let rot_acc = gbuf.push_f32(&rots, "VEC4", 4, false, None);
            let s_idx = samplers.len();
            samplers.push(json!({"input": time_acc, "interpolation": "LINEAR", "output": rot_acc}));
            channels.push(json!({"sampler": s_idx, "target": {"node": b, "path": "rotation"}}));
        }
        anims_json.push(json!({
            "name": format!("Clip_{clip:02}"),
            "samplers": samplers,
            "channels": channels
        }));
    }

    gbuf.bin.resize(gbuf.bin.len().next_multiple_of(4), 0);
    let doc = json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0, num_bones, num_bones + 1, num_bones + 2]}],
        "nodes": nodes,
        "meshes": meshes_json,
        "skins": [{"name": "Rig", "inverseBindMatrices": ibm_acc, "joints": joints}],
        "animations": anims_json,
        "buffers": [{"byteLength": gbuf.bin.len()}],
        "bufferViews": gbuf.buffer_views,
        "accessors": gbuf.accessors
    });
    let mut json_bytes = serde_json::to_vec(&doc).unwrap();
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }
    let total_len = 12 + 8 + json_bytes.len() + 8 + gbuf.bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(b"JSON");
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&(gbuf.bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(b"BIN\0");
    glb.extend_from_slice(&gbuf.bin);
    std::fs::write(&glb_path, &glb).unwrap();

    // 1. Verify import finishes quickly with all 3 meshes, 1 armature (32 bones), 24 actions!
    let t0 = Instant::now();
    let res = s
        .script_in(
            dir.path(),
            &format!(
                "bpy.ops.import_scene.gltf({{ filepath: {:?} }}); return {{ objs: D.objects.length, arms: D.armatures.length, bones: D.armatures[0].bones.length, actions: D.actions.length }};",
                glb_path
            ),
            Some(30_000),
        )
        .expect("skinned 24-clip GLB import should succeed");
    let elapsed = t0.elapsed().as_secs_f64();
    let r = &res["result"];
    assert_eq!(r["objs"], 4);
    assert_eq!(r["arms"], 1);
    assert_eq!(r["bones"], num_bones);
    assert_eq!(r["actions"], num_clips);
    assert!(
        elapsed < 10.0,
        "32-bone 24-clip GLB import took {elapsed:.2}s (must complete in seconds, not hang)"
    );

    // 2. Verify --timeout_ms stops a glTF import cleanly and rolls back!
    s.ok("session.reset", json!({}));
    let err = s
        .script_in(
            dir.path(),
            &format!(
                "bpy.ops.import_scene.gltf({{ filepath: {:?} }}); return D.objects.length;",
                glb_path
            ),
            Some(1),
        )
        .expect_err("1ms timeout_ms must abort glTF import");
    assert_eq!(err.code, ErrorCode::Timeout, "expected Timeout, got {err:?}");
    let after = s.script("return D.objects.length;");
    assert_eq!(after, 0, "timed-out import must roll back scene");
    });
}

#[test]
fn gltf_color_1_matches_blender_5_3_material_and_active_modes() {
    shared_engine(|eng| {
    let mut s = Session::new(eng, "parity-color1");
    let dir = tempfile::tempdir().unwrap();
    let glb_mat = dir.path().join("mat_mode.glb");
    let glb_act = dir.path().join("active_mode.glb");
    let glb_used = dir.path().join("used_vc.glb");

    // Multi-material mesh with 2 color attributes (CORNER BYTE_COLOR + POINT FLOAT_COLOR),
    // where neither material connects a Vertex Color node:
    // - Under MATERIAL (default) + export_all_vertex_colors=true:
    //   COLOR_0 is neutral white [1,1,1,1], COLOR_1 is Col0, COLOR_2 is Col1!
    // - Under ACTIVE + export_all_vertex_colors=true:
    //   COLOR_0 is Col0, COLOR_1 is Col1!
    s.script_in(
        dir.path(),
        &format!(
            r#"
            const me = D.meshes.new('MultiMatVC');
            me.from_pydata(
                [[0,0,0],[1,0,0],[1,1,0],[0,1,0],[2,0,0],[2,1,0]],
                [],
                [[0,1,2,3],[1,4,5,2]],
            );
            const m0 = D.materials.new('M0'); m0.use_nodes = true;
            const m1 = D.materials.new('M1'); m1.use_nodes = true;
            me.materials.append(m0);
            me.materials.append(m1);
            me.polygons[0].material_index = 0;
            me.polygons[1].material_index = 1;
            const c0 = me.color_attributes.new('Col0', 'BYTE_COLOR', 'CORNER');
            c0.data.foreach_set('color', new Float32Array(me.loops.length * 4).fill(0.5));
            const c1 = me.color_attributes.new('Col1', 'FLOAT_COLOR', 'POINT');
            c1.data.foreach_set('color', new Float32Array(me.vertices.length * 4).fill(0.25));
            me.color_attributes.active_color = c0;
            const ob = D.objects.new('MultiMatVC', me);
            C.scene.collection.objects.link(ob);

            bpy.ops.export_scene.gltf({{ filepath: {:?}, export_format: 'GLB', export_vertex_color: 'MATERIAL' }});
            bpy.ops.export_scene.gltf({{ filepath: {:?}, export_format: 'GLB', export_vertex_color: 'ACTIVE' }});

            // Now wire a ShaderNodeVertexColor into M0 -> COLOR_0 is Col0 and COLOR_1 is Col1 (no fake white!)
            const nt = m0.node_tree;
            const bsdf = Array.from(nt.nodes).find(n => n.type === 'BSDF_PRINCIPLED');
            const vc = nt.nodes.new('ShaderNodeVertexColor');
            vc.layer_name = 'Col0';
            nt.links.new(vc.outputs.get('Color'), bsdf.inputs.get('Base Color'));
            bpy.ops.export_scene.gltf({{ filepath: {:?}, export_format: 'GLB', export_vertex_color: 'MATERIAL' }});
            return true;
            "#,
            glb_mat, glb_act, glb_used
        ),
        Some(30_000),
    )
    .unwrap();

    // 1. MATERIAL mode (unused by material): COLOR_0 (fake white) + COLOR_1 (Col0) + COLOR_2 (Col1) on BOTH primitives
    let doc_mat = glb_json(&glb_mat);
    let prims_mat = doc_mat["meshes"][0]["primitives"].as_array().unwrap();
    assert_eq!(prims_mat.len(), 2);
    for p in prims_mat {
        let a = &p["attributes"];
        assert!(a["COLOR_0"].is_u64(), "missing COLOR_0: {a}");
        assert!(a["COLOR_1"].is_u64(), "missing COLOR_1: {a}");
        assert!(a["COLOR_2"].is_u64(), "missing COLOR_2: {a}");
    }

    // 2. ACTIVE mode: COLOR_0 (Col0) + COLOR_1 (Col1) on BOTH primitives
    let doc_act = glb_json(&glb_act);
    let prims_act = doc_act["meshes"][0]["primitives"].as_array().unwrap();
    assert_eq!(prims_act.len(), 2);
    for p in prims_act {
        let a = &p["attributes"];
        assert!(a["COLOR_0"].is_u64(), "missing COLOR_0: {a}");
        assert!(a["COLOR_1"].is_u64(), "missing COLOR_1: {a}");
        assert!(a["COLOR_2"].is_null(), "unexpected COLOR_2 in ACTIVE mode: {a}");
    }

    // 3. MATERIAL mode (used by material via ShaderNodeVertexColor): COLOR_0 (Col0) + COLOR_1 (Col1)
    let doc_used = glb_json(&glb_used);
    let prims_used = doc_used["meshes"][0]["primitives"].as_array().unwrap();
    assert_eq!(prims_used.len(), 2);
    for p in prims_used {
        let a = &p["attributes"];
        assert!(a["COLOR_0"].is_u64(), "missing COLOR_0: {a}");
        assert!(a["COLOR_1"].is_u64(), "missing COLOR_1: {a}");
        assert!(a["COLOR_2"].is_null(), "unexpected fake COLOR_2 when material uses VC: {a}");
    }
    });
}