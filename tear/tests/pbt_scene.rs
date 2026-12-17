//! Real Blender transactions. Each generated (and shrunk) case starts from a
//! reset session on the shared engine thread, with a private filesystem.
#[path = "support/scene.rs"]
mod scene;
use ba_commands::handlers::script;
use ba_protocol::{BaConfig, CommandError};
use blender_sys::shared_engine;
use scene::Scene;
use serde_json::{Value, json};
use std::fs;
use tear_pbt::prelude::*;

#[tear_pbt::test(profile = "pr")]
fn limits() {
    property(r#gen::u64_range(0..=u32::MAX as u64 + 1), |_, n| {
        let empty = json!({});
        prop_assert_eq!(script::max_heap_mb(&empty), 4096);
        prop_assert_eq!(script::max_objects(&empty), 20_000_000);
        prop_assert_eq!(script::max_array_length(&empty), 67_108_864);
        let custom = json!({"max_heap_mb":n,"max_objects":n,"max_array_length":n});
        prop_assert_eq!(script::max_heap_mb(&custom), n.max(1));
        for cap in [
            script::max_objects(&custom),
            script::max_array_length(&custom),
        ] {
            prop_assert_eq!(cap, n.clamp(1, u32::MAX as u64));
        }
    })
    .example(0)
    .example(u32::MAX as u64 + 1)
    .property_id("P-SCR-5")
    .seed(0x0510_0235)
    .check();
}

#[tear_pbt::test(profile = "pr")]
fn binary_rollback() {
    property(r#gen::tuple((r#gen::vec(r#gen::u8_range(0..=255), 1..=64), r#gen::u8_range(0..=1))), |_, (bytes, slot)| {
        shared_engine(move |eng| {
            let mut s = Scene::new(eng);
            let dir = tempfile::tempdir().unwrap();
            let root = dir.path().join("output");
            fs::create_dir(&root).unwrap();
            let entry = dir.path().join("solver.js");
            let original = [0, 255, 128, 10];
            fs::write(root.join("old"), original).unwrap();
            fs::write(
                &entry,
                r#"
                const data=new Uint8Array(params.bytes);
                fs.write_bytes('old',new Uint8Array([0]));
                fs.write_bytes('old',data);
                fs.write_bytes('new',fs.read_bytes('old'));
                D.images.new("Audit",4,4);
                await ba.image.save({image:"Audit",path:params.image});
                if (!fs.exists("audit.png")) throw new Error("missing saved image");
                const ob=D.objects.new("Quad",D.meshes.new("Quad"));
                C.scene.collection.objects.link(ob);
                ob.data.materials.append(D.materials.new("A"));
                ob.data.materials.append(D.materials.new("B"));
                const u=params.bytes[0]/256;
                bulk.mesh_upload({object:"Quad",positions:new Float32Array([0,0,0,1,0,0,1,1,0,0,1,0]),
                    face_vertices:new Int32Array([0,1,2,3]),face_sizes:new Int32Array([4]),
                    material_indices:new Int32Array([params.slot]),uvs:new Float32Array([u,0,1,0,1,1,0,1]),
                    colors:new Float32Array(params.invalid?15:16).fill(u)});
                ob.modifiers.new("smooth","SUBSURF").levels=1;
                const raw=bulk.mesh_read({object:"Quad",evaluated:false});
                const m=bulk.mesh_read({object:"Quad",evaluated:true});
                return [[...fs.read_bytes('new')],raw.uvs[0]===u,Math.abs(raw.colors[0]-u)<1e-6,
                    raw.positions.length,m.positions.length,m.uvs.length,m.colors.length,[...m.material_indices]];
            "#,
            )
            .unwrap();
            let probe = "return [D.objects.length,D.meshes.length,D.materials.length,C.scene.frame_current]";
            let before = s.js(probe);
            let dirty = s.state.dirty;
            for invalid in [false, true] {
                let result = s.call(
                    "script.run",
                    json!({"path":entry,"root":root,"rollback":!invalid,"atomic":true,
                    "params":{"image":root.join("audit.png"),"bytes":bytes,"slot":slot,"invalid":invalid}}),
                );
                if invalid {
                    let err = result.unwrap_err();
                    assert!(err.message.contains("colors"), "{err:?}");
                } else {
                    assert_eq!(result.unwrap()["result"], json!([bytes, true, true, 12, 27, 32, 64, [slot, slot, slot, slot]]));
                }
                assert_eq!(s.state.dirty, dirty);
                assert_eq!(s.js(probe), before);
                assert_eq!(fs::read(root.join("old")).unwrap(), original);
                assert!(!root.join("new").exists());
                assert!(!root.join("audit.png").exists());
                assert!(s.state.snapshots.is_empty());
            }
            let fail = dir.path().join("outside.js");
            fs::write(&fail, "fs.write_bytes('../solver.js',new Uint8Array([1]));").unwrap();
            let saved = fs::read(&entry).unwrap();
            assert_eq!(s.js("return D.images.get('Audit')===null;"),true);
            assert!(s.call("script.run", json!({"path":fail,"root":root})).is_err());
            assert_eq!(fs::read(entry).unwrap(), saved);
        });
    })
    .example((vec![0, 255, 128], 1))
    .runs(4)
    .property_id("P-SCR-6")
    .seed(0x0510_0226)
    .check();
}

#[tear_pbt::test(profile = "pr")]
fn post_reload() {
    property(
        r#gen::tuple((r#gen::u8_range(2..=25), r#gen::constant_from(vec!["wm.context_toggle", "node.add_node", "script.execute_preset"]))),
        |_, (frame, op)| {
            shared_engine(move |engine| {
                let mut s = Scene::new(engine);
                let missing = s.call("script.run", json!({"code":format!("await bpy.ops.{op}();")})).unwrap_err();
                assert!(missing.message.contains("Operator not found"), "{missing:?}");
                let dir = tempfile::tempdir().unwrap();
                let path = dir.path().canonicalize().unwrap().join(format!("take {frame}.blend"));
                let reply = s.ok(
                    "script.run",
                    json!({"root":dir.path(),"params":{"frame":frame},"code":r#"
                const t=D.node_groups.new('Review','CompositorNodeTree');
                t.interface.new_socket('Image',{in_out:'OUTPUT',socket_type:'NodeSocketColor'});
                const src=t.nodes.new('CompositorNodeRLayers'),out=t.nodes.new('NodeGroupOutput');
                t.links.new(src.outputs.get('Image'),out.inputs.get('Image'));
                C.scene.compositing_node_group=t;
                C.scene.frame_current=params.frame;
            "#,"post":{"save":path}}),
                );
                let display = reply["post"]["save"]["path"].as_str().unwrap_or_else(|| panic!("{reply}"));
                assert!(!display.starts_with(r"\\?\"));
                assert_eq!(fs::canonicalize(display).unwrap(), path);
                let probe = "const t=C.scene.compositing_node_group; return [t.name,t.links.length,t.interface.items_tree[0].name,C.scene.frame_current]";
                let before = s.js(probe);
                assert_eq!(before, json!(["Review", 1, "Image", frame]));
                let digest = s.ok("session.info", json!({"digest":true}))["digest"].clone();
                assert!(digest["scene"].is_string());
                for _ in 0..2 {
                    s.ok("session.open", json!({"path":display}));
                    assert_eq!(s.ok("session.info", json!({"digest":true}))["digest"], digest);
                    assert_eq!(s.js(probe), before);
                }
            });
        },
    )
    .runs(3)
    .property_id("P-SCR-7")
    .seed(0x0510_0241)
    .check();
}

#[tear_pbt::test(profile = "pr")]
fn inspection_views() {
    property(r#gen::i32_range(4..=12), |_, z| {
        shared_engine(move |engine| {
            let mut s = Scene::new(engine);
            s.js(r#"
                const sc=C.scene;
                sc.render.engine='CYCLES'; sc.cycles.samples=1; sc.cycles.use_denoising=false;
                const cam=D.objects.new('Camera',D.cameras.new('Camera'));
                sc.collection.objects.link(cam); cam.location=[0,0,8]; sc.camera=cam;
                bpy.ops.mesh.primitive_cube_add();
            "#);
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("view.png");
            let pose = json!({"location":[0,0,z],"target":[0,0,0]});
            let probe = "return [D.objects.length,D.cameras.length,C.scene.camera.name,C.scene.frame_current,C.scene.render.engine,D.is_dirty]";
            let before = s.js(probe);
            let revision = (s.state.mirror.revision(), s.state.dirty);
            for (cmd, params) in [
                ("render.frame", json!({"path":path,"view":pose})),
                (
                    "render.contact_sheet",
                    json!({"path":path,"views":[pose,{"location":[z,0,0],"target":[0,0,0],"frame":3}],"cols":2,"tile_width":64,"tile_height":64}),
                ),
            ] {
                let reply = s.ok(cmd, params.clone());
                if cmd == "render.frame" {
                    assert_eq!(reply["camera_source"], "view");
                } else {
                    assert_eq!(reply["frames"], json!([1, 3]));
                }
                assert!(image::open(&path).is_ok());
                assert_eq!((s.state.mirror.revision(), s.state.dirty), revision);
                assert_eq!(s.js(probe), before);
                for preset in ["workbench", "wireframe"] {
                    let mut denied = params.clone();
                    denied["preset"] = json!(preset);
                    assert!(s.call(cmd, denied).is_err());
                    assert_eq!((s.state.mirror.revision(), s.state.dirty), revision);
                    assert_eq!(s.js(probe), before);
                }
            }
        });
    })
    .runs(2)
    .property_id("P-VIEW-1")
    .seed(0x0510_0228)
    .check();
}

#[tear_pbt::test(profile = "pr")]
fn support_and_budget() {
    property(r#gen::i32_range(1..=20), |_, gap| {
        shared_engine(move |engine| {
            let mut s = Scene::new(engine);
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("box.glb");
            s.js("bpy.ops.mesh.primitive_plane_add({size:10}); C.active_object.name='Floor'; bpy.ops.mesh.primitive_cube_add({size:1}); C.active_object.name='Box';");
            s.js(r#"
                const mat=D.materials.new('Paint');
                mat.use_nodes=true;
                const tree=mat.node_tree, tex=tree.nodes.new('ShaderNodeTexImage');
                tex.image=D.images.new('Albedo',64,32);
                tex.image.pixels.foreach_set(new Float32Array(64*32*4).fill(0.5));
                tree.links.new(tex.outputs['Color'],tree.nodes.get('Principled BSDF').inputs['Base Color']);
                D.objects.get('Box').data.materials.append(mat);
            "#);
            s.js("const key=D.objects.new('Key',D.lights.new('Key','SPOT')); C.scene.collection.objects.link(key); key.location=[0,0,5];");
            for (angle, expected) in [(0., 1.), (std::f64::consts::PI, 0.)] {
                s.js(&format!("D.objects.get('Key').rotation_euler.x={angle};"));
                let report = s.ok("scene.validate", json!({"targets":[{"subject":"Box","light":"Key"}]}));
                assert_eq!(report["targets"][0]["in_cone_ratio"].as_f64(), Some(expected));
            }
            for (sign, state) in [(1, "floating"), (0, "resting"), (-1, "penetrating")] {
                let z = f64::from(sign * gap) / 100.;
                s.js(&format!("D.objects.get('Box').location.z={};", 0.5 + z));
                let report = s.ok("scene.validate", json!({"targets":[{"subject":"Box","support":"Floor"}]}));
                let target = &report["targets"][0];
                assert_eq!(target["state"], state, "{target}");
                assert!((target["clearance"].as_f64().unwrap() - z).abs() < 1e-5);
            }
            assert!(s.call("asset.export", json!({"path":path,"budget":{"triangles":13}})).is_err());
            assert!(!path.exists());
            let ok = s.ok("asset.export", json!({"path":path,"budget":{"triangles":14},"max_texture_edge":16}));
            assert_eq!(ok["gltf"]["triangles"], 14);
            assert_eq!(ok["gltf"]["max_texture_edge"],16);
            let compressed = s.ok("asset.export",json!({"path":dir.path().join("packed.glb"),"gltf_compression":"meshopt"}));
            assert_eq!(compressed["gltf"]["triangles"],ok["gltf"]["triangles"]);
            assert_eq!(s.js("return Array.from(D.images.get('Albedo').size);"),json!([64,32]));
            let bytes = fs::read(&path).unwrap();
            assert!(s.call("asset.export", json!({"path":path,"format":"FBX"})).is_err());
            assert_eq!(fs::read(&path).unwrap(), bytes);
        });
    })
    .runs(3)
    .property_id("P-VIEW-2")
    .seed(0x0510_0191)
    .check();
}

#[tear_pbt::test(profile = "pr")]
fn sequence_inputs() {
    property(r#gen::u8_range(2..=7), |_, n| {
        shared_engine(move |engine| {
            ba_commands::render_executor::install(Some(Box::new(InputLane)));
            let _reset = ResetLane;
            let mut s = Scene::new(engine);
            let dir = tempfile::tempdir().unwrap();
            let png = |i| dir.path().join(format!("plate_{i:04}.png"));
            for i in 1..=n {
                image::RgbImage::from_pixel(8, 8, image::Rgb([i, 20, 60]))
                    .save(png(i))
                    .unwrap();
            }
            s.ok(
                "script.run",
                json!({"code":"D.images.load(params.path);","params":{"path":png(1)}}),
            );
            image::RgbImage::new(16, 8).save(png(n)).unwrap();
            s.state.inputs.verify().expect("still reads no siblings");
            s.js("D.images.get('plate_0001.png').source='SEQUENCE';");
            let err = s.state.inputs.verify().unwrap_err();
            assert!(
                err.message.contains(&format!("plate_{n:04}.png")),
                "{err:?}"
            );
            s.js("D.images.get('plate_0001.png').reload();");
            s.state.inputs.verify().unwrap();
            fs::remove_file(png(n)).unwrap();
            assert!(s.state.inputs.verify().is_err());
        });
    })
    .runs(3)
    .property_id("P-VIEW-3")
    .seed(0x0510_0229)
    .check();
}

#[tear_pbt::test(profile = "pr")]
fn cycles_policy() {
    property(r#gen::i32_range(1..=5), |_, frame| {
        shared_engine(move |engine| {
            let mut s = Scene::new(engine);
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("frame.png");
            s.js(r#"
                const sc=C.scene;
                sc.render.engine='CYCLES'; sc.cycles.device='GPU'; sc.cycles.samples=1;
                sc.cycles.use_denoising=true;
                const cam=D.objects.new('Cam',D.cameras.new('Cam'));
                sc.collection.objects.link(cam); sc.camera=cam;
            "#);
            // Simulate a file authored on NVIDIA. Metal hides OPTIX from the RNA enum
            // but the stored integer is still a valid input to the render adapter.
            use blender_sys::rna;
            rna::begin().unwrap();
            let cycles = rna::path_resolve(rna::root(1).unwrap(), "scene.cycles", false).unwrap();
            let stored =
                engine.rna_idprop_set_typed((cycles.num as u64) >> 16, "denoiser", "int", "2");
            rna::end();
            stored.unwrap();
            for device in ["AUTO", "CPU"] {
                let before = blender_sys::cycles_denoiser_changes();
                let r = s.ok(
                    "render.frame",
                    json!({"frame":frame,"device":device,"path":path,"strict_warnings":true}),
                );
                assert_eq!(r["device"], "CPU");
                if device == "AUTO" {
                    assert!(r["device_fallback_reason"].is_string(), "{r}");
                } else {
                    assert!(r.get("device_fallback_reason").is_none());
                }
                assert!(blender_sys::cycles_denoiser_changes() > before);
                assert_eq!(image::image_dimensions(&path).unwrap(), (32, 32));
                assert_eq!(
                    s.js("return [C.scene.cycles.device,C.scene.cycles.get('denoiser')]"),
                    json!(["GPU", 2])
                );
            }
        });
    })
    .runs(2)
    .property_id("P-VIEW-4")
    .seed(0x0510_0235)
    .check();
}

#[tear_pbt::test(profile = "pr")]
fn keyed_order() {
    property(r#gen::i32_range(2..=20), |_, frame| {
        shared_engine(move |engine| {
            let mut s = Scene::new(engine);
            for trap in [true, false] {
                let reply = s.ok(
                    "script.run",
                    json!({"params":{"trap":trap,"frame":frame},"code":r#"
                    const ob=D.objects.new('Jump',null);
                    C.scene.collection.objects.link(ob);
                    C.scene.frame_set(1);
                    ob.location.z=1;
                    ob.keyframe_insert("location",2);
                    if (params.trap) ob.location.z=2;
                    C.scene.frame_set(params.frame);
                    if (!params.trap) ob.location.z=2;
                    ob.keyframe_insert("location",2);
                    return ob.location.z;
                "#}),
                );
                assert_eq!(reply["result"].as_f64(), Some(if trap { 1. } else { 2. }));
                assert_eq!(
                    reply["warnings"]
                        .to_string()
                        .contains("F-curve's old value"),
                    trap,
                    "{reply}"
                );
            }
        });
    })
    .runs(3)
    .property_id("P-SCR-8")
    .seed(0x0510_0155)
    .check();
}

// Input verification is enabled only for sessions with a render lane.
struct InputLane;
impl ba_commands::render_executor::RenderExecutor for InputLane {
    fn reserve(&mut self, _: &BaConfig) -> Result<bool, CommandError> {
        Ok(true)
    }
    fn configure(&mut self, _: &str) -> Result<(), CommandError> {
        Ok(())
    }
    fn execute(
        &mut self,
        task: ba_commands::render_executor::Task,
    ) -> Result<ba_commands::render_executor::Outcome, CommandError> {
        use ba_commands::render_executor::{Outcome, Scene};
        let kind = match task.scene {
            Scene::Exact { .. } => "exact",
            Scene::Patch(_) => "patch",
        };
        Ok(Outcome::Rendered(json!({"sync":kind})))
    }
    fn tick(&mut self) {}
    fn identity(&self) -> Option<Value> {
        None
    }
}
struct ResetLane;
impl Drop for ResetLane {
    fn drop(&mut self) {
        ba_commands::render_executor::install(None);
    }
}

#[tear_pbt::test(profile = "pr")]
fn edit_mesh() {
    property(r#gen::u8_range(1..=4), |_, cuts| {
        shared_engine(move |engine| {
            let mut s = Scene::new(engine);
            s.ok(
                "script.run",
                json!({"params":{"cuts":cuts},"code":r#"
                C.scene.tool_settings.snap_elements=['VERTEX','EDGE'];
                bpy.ops.mesh.primitive_cube_add();
                bpy.ops.object.mode_set({mode:'EDIT'});
                bpy.ops.mesh.select_all({action:'SELECT'});
                bpy.ops.mesh.subdivide({number_cuts:params.cuts});
            "#}),
            );
            let err = s
                .call(
                    "script.run",
                    json!({"atomic":true,"code":r#"
                bpy.ops.mesh.delete({type:'VERT'});
                C.scene.tool_settings.snap_elements='VERTEX';
            "#}),
                )
                .unwrap_err();
            assert!(err.message.contains("snap_elements"), "{err:?}");
            let restored = s.js(r#"
                const mode=C.active_object.mode;
                bpy.ops.object.mode_set({mode:'OBJECT'});
                return [mode,C.active_object.data.vertices.length,Array.from(C.scene.tool_settings.snap_elements).sort()];
            "#);
            // Six n×n grids share the original cube's edges and corners.
            let n = u32::from(cuts) + 1;
            assert_eq!(restored, json!(["EDIT", 6 * n * n + 2, ["EDGE", "VERTEX"]]));
        });
    })
    .runs(3)
    .property_id("P-SCR-9")
    .seed(0x0510_0166)
    .check();
}

/// The farm gets only the numbered volume samples touched by the shot,
/// including repeated frames. Compare the actual bytes past the blend.
#[tear_pbt::test(profile = "pr")]
fn vdb_transfer() {
    use ba_commands::render_export::fluids::Bundle;
    use ba_fluid_gpu::{
        gas_solver::{GasBrickData, GasVolumeFrame},
        vdb_writer::write_vdb_bytes,
    };
    property(r#gen::i32_range(0..=6), |_, offset| {
        shared_engine(move |engine| {
            let mut s = Scene::new(engine);
            let dir = tempfile::tempdir().unwrap();
            let base = dir.path().canonicalize().unwrap();
            let file = |n| base.join(format!("mist_{n:04}.vdb"));
            let mut expected = vec![];
            for i in [1, 3] {
                let mut brick = GasBrickData::new([0; 3], 300.);
                brick.density[0] = i as f32;
                let data = write_vdb_bytes(
                    &GasVolumeFrame {
                        frame: i as u32,
                        resolution: [16; 3],
                        domain_min: [0.; 3],
                        voxel_size: 1.,
                        active_bricks: vec![brick],
                        total_density: i as f64,
                        max_temp_k: 300.,
                        step_ms: 0.25,
                    },
                    false,
                )
                .unwrap();
                fs::write(file(offset + i), &data).unwrap();
                expected.extend(data);
            }
            s.ok(
                "script.run",
                json!({"params":{"offset":offset},"code":r#"
                C.scene.render.engine='CYCLES';
                const cam=D.objects.new('Cam',D.cameras.new('Cam'));
                C.scene.collection.objects.link(cam); C.scene.camera=cam;
                const v=D.volumes.new('Cloud');
                C.scene.collection.objects.link(D.objects.new('Cloud',v));
                v.filepath='//mist_0001.vdb'; v.is_sequence=true;
                v.frame_start=1; v.frame_duration=3; v.frame_offset=params.offset; v.sequence_mode='REPEAT';
            "#}),
            );
            s.ok("session.save", json!({"path":base.join("mist.blend")}));
            let frames = [1, 3, 4, 6];
            let bundle = Bundle::capture(engine, &base, &frames, true).unwrap().unwrap();
            let data = &bundle.bytes[bundle.blend().len()..];
            assert!(data.starts_with(&expected));
            assert!(data.len() < 2 * expected.len());
            fs::remove_file(file(offset + 3)).unwrap();
            assert!(Bundle::capture(engine, &base, &frames, true).is_err());
        });
    })
    .runs(3)
    .property_id("P-FARM-11")
    .seed(0x0510_0243)
    .check();
}

#[tear_pbt::test(profile = "pr")]
fn vertex_masks() {
    property(r#gen::usize_range(0..=7), |_, index| {
        shared_engine(move |engine| {
            let mut s = Scene::new(engine);
            s.js("bpy.ops.mesh.primitive_cube_add(); C.active_object.name='B';");
            let read = "return Array.from(D.objects.get('B').data.vertices).map(v=>v.co.toArray())";
            for mut op in [
                json!({"op":"smooth","iterations":2,"factor":0.5}),
                json!({"op":"gaussian_deform","radius":4.0,"delta":0.1}),
                json!({"op":"transform","translate":[0,0,1]}),
            ] {
                op["selection"] = json!({"verts":[index]});
                let before = s.js(read);
                s.ok("mesh.bmesh_ops", json!({"object":"B","ops":[op]}));
                let after = s.js(read);
                for i in 0..8 {
                    assert_eq!(before[i] != after[i], i == index, "{op}");
                }
            }
            let saved = s.js(read);
            assert!(
                s.call(
                    "mesh.bmesh_ops",
                    json!({"object":"B","ops":[
                        {"op":"smooth","selection":{"verts":[8]}}
                    ]})
                )
                .is_err()
            );
            assert_eq!(s.js(read), saved);
        });
    })
    .runs(4)
    .property_id("P-SCR-10")
    .seed(0x0510_0164)
    .check();
}

/// A repeated render to one output must not alias a stale preview. Refusal
/// to publish into a file-as-directory must leave its bytes intact.
#[tear_pbt::test(profile = "pr")]
fn preview_identity() {
    property(r#gen::u8_range(1..=5), |_, power| {
        shared_engine(move |engine| {
            let mut s = Scene::new(engine);
            let dir = tempfile::tempdir().unwrap();
            let out = dir.path().join("frame.png");
            s.js(r#"
                const sc = C.scene;
                sc.render.engine='CYCLES'; sc.cycles.samples=1; sc.cycles.use_denoising=false;
                const cam=D.objects.new('Cam',D.cameras.new('Cam'));
                sc.collection.objects.link(cam); sc.camera=cam;
                sc.world=D.worlds.new('Sky'); sc.world.use_nodes=true;
                sc.render.film_transparent=false;
            "#);
            let mut previews = Vec::new();
            for colour in [[power,0,0,1], [0,power,0,1]] {
                s.ok("script.run", json!({"params":{"colour":colour},"code":
                    "C.scene.world.node_tree.nodes['Background'].inputs['Color'].default_value=params.colour;"}));
                let r=s.ok("render.frame",json!({"path":out}));
                let preview=r["preview"]["path"].as_str().unwrap().to_owned();
                assert_eq!(fs::read(&preview).unwrap(),fs::read(&out).unwrap());
                previews.push(preview);
            }
            assert_ne!(previews[0],previews[1]);
            let saved=fs::read(&out).unwrap();
            assert!(s.call("render.frame",json!({"path":out.join("bad.png")})).is_err());
            assert_eq!(fs::read(out).unwrap(),saved);
        });
    }).runs(2).property_id("P-VIEW-6").seed(0x0510_0130).check();
}

/// Observe the actual actor dispatch while substituting only the renderer.
#[tear_pbt::test(profile = "pr")]
fn warm_save() {
    property(r#gen::u16_range(101..=500), |_, power| {
        shared_engine(move |engine| {
            let mut s = Scene::new(engine);
            let dir = tempfile::tempdir().unwrap();
            s.js("const o=D.objects.new('Lamp',D.lights.new('Lamp','AREA')); C.scene.collection.objects.link(o); o.data.energy=100;");
            ba_commands::render_executor::install(Some(Box::new(InputLane)));
            let _reset = ResetLane;
            let render = |s: &mut Scene<'_>| s.ok("render.frame",json!({"engine":"BLENDER_EEVEE","device":"GPU"}));
            assert_eq!(render(&mut s)["sync"], "exact");
            s.js(&format!("D.lights.get('Lamp').energy={power};"));
            s.ok("session.save",json!({"copy":true,"path":dir.path().join("copy.blend")}));
            assert!(s.state.mirror.active());
            assert_eq!(render(&mut s)["sync"], "patch");
            s.ok("session.reset", json!({}));
            assert_eq!(render(&mut s)["sync"], "exact");
        });
    }).runs(3).property_id("P-VIEW-7").seed(0x0510_0175).check();
}

#[tear_pbt::test(profile = "pr")]
fn snapshot_bytes() {
    property(r#gen::vec(r#gen::u8_range(0..=255), 1..=48), |_, bytes| {
        shared_engine(move |engine| {
            let mut s = Scene::new(engine);
            let dir = tempfile::tempdir().unwrap();
            let root = dir.path().canonicalize().unwrap();
            let file = root.join("capture");
            let original = vec![0xff; bytes.len() + 1];
            fs::write(&file, &original).unwrap();
            s.ok("snapshot.save", json!({"name":"before"}));
            for external in [false, true] {
                let reply = s.ok(
                    "script.run",
                    json!({"root":root,"params":{"data":bytes},"code":r#"
                    const padded = new Uint8Array([99,...params.data,88]);
                    fs.write_bytes('capture',padded.subarray(1,padded.length-1));
                    return [[...fs.read_bytes('capture',{offset:1})],
                            fs.read_bytes('capture',{offset:params.data.length}).length];
                "#}),
                );
                assert_eq!(reply["result"], json!([&bytes[1..], 0]));
                assert_eq!(fs::read(&file).unwrap(), bytes);
                if external {
                    fs::write(&file, b"outside").unwrap();
                }
                let restored = s.ok("snapshot.restore", json!({"name":"before"}));
                let key = if external {
                    "changed_outside"
                } else {
                    "restored"
                };
                assert_eq!(restored["files"][key].as_array().unwrap().len(), 1);
                let expected = if external {
                    b"outside".as_slice()
                } else {
                    &original
                };
                assert_eq!(fs::read(&file).unwrap(), expected);
            }
        });
    })
    .example(vec![0])
    .runs(3)
    .property_id("P-SCR-11")
    .seed(0x0510_0182)
    .check();
}

/// Solidifying a mirrored plane gives a box with an analytic world-space distance.
#[tear_pbt::test(profile = "pr")]
fn mesh_distance() {
    property(r#gen::i32_range(-40..=40), |_, x| {
        shared_engine(move |engine| {
            let mut s = Scene::new(engine);
            let mut result = s.ok("script.run", json!({"params":{"x":x},"code":r#"
                C.scene.unit_settings.system="METRIC";
                C.scene.unit_settings.scale_length=0.5;
                bpy.ops.mesh.primitive_plane_add({size:2,location:[7,0,0]});
                const ob=C.active_object;
                ob.scale=[-2,3,1];
                const positions=new Float32Array([99,7,0,-0.5, 9,0,0, 12,0,5, 7+params.x/8,0,0]).subarray(1);
                const read=()=>bulk.mesh_distance({object:ob.name,positions}).distances;
                const open=read();
                const m=ob.modifiers.new("Box","SOLIDIFY");
                m.offset=0; m.thickness=2;
                const box=read();
                if (!(box instanceof Float32Array)) throw Error("Expected Float32Array");
                return [open[0],...box];
            "#}));
            let got: Vec<f64> = serde_json::from_value(result["result"].take()).unwrap();
            let d = (f64::from(x.abs()) / 8. - 2.).max(-1.) * 0.5;
            assert_eq!(got, [0.25, -0.25, 0., 2.5, d]);
        });
    })
    .example(0)
    .example(16)
    .property_id("P-SCR-12")
    .seed(0x0510_0183)
    .check();
}

/// P-LINT-1: compare the complete finding set with independently injected faults.
/// The baseline records the weld even though the default report hides it.
#[tear_pbt::test(profile = "pr")]
fn lint_bug_injection() {
    property(r#gen::tuple((r#gen::i32_range(5..=30),r#gen::bool(),r#gen::i32_range(3..=8))),|_,(cm,reverse,stretch)|{
        shared_engine(move |engine|{
            let mut s=Scene::new(engine);
            let dir=tempfile::tempdir().unwrap();
            let path=dir.path().join("base.json");
            s.js(r#"
                for(const [name,x] of [["Kit",6],["Weld",7.5]]) {
                    await bpy.ops.mesh.primitive_cube_add({size:2,location:[x,0,0]});
                    C.view_layer.objects.active.name=name;
                }
            "#);
            let base=s.ok("scene.lint",json!({"frames":"1:3","step":2,"save_baseline":path}));
            assert_eq!(base["findings"],json!([]));
            let inner=if reverse {"Zipper"} else {"Button"};
            s.ok("script.run",json!({"params":{"inner":inner,"x":1.4-cm as f64/100.,"stretch":stretch},"code":r#"
                for(const [name,x,size] of [["Torso",0,2],["Hand",2,0.8],[params.inner,0,0.2],["Touch",9.5,2]]) {
                    await bpy.ops.mesh.primitive_cube_add({size,location:[x,0,0]});
                    C.view_layer.objects.active.name=name;
                }
                const hand=D.objects["Hand"];
                hand.keyframe_insert("location",{frame:1});
                hand.location=[params.x,0.1,0]; hand.keyframe_insert("location",{frame:3});
                for(const [name,x,scale] of [["Clean",12,1],["Stretch",14,params.stretch],["Mirror",16,-1]]) {
                    const ob=D.objects.new(name,D.meshes.new(name)); C.scene.collection.objects.link(ob);
                    ob.location=[x,0,0];
                    bulk.mesh_upload({object:name,positions:new Float32Array([0,0,0,1,0,0,1,1,0,0,1,0]),
                        face_vertices:new Int32Array([0,1,2,3]),face_sizes:new Int32Array([4]),
                        uvs:new Float32Array([0,0,scale,0,scale,1,0,1])});
                }
                C.scene.frame_set(2);
            "#})) ;
            let out=s.ok("scene.lint",json!({"frames":"1:3","step":2,"baseline":path}));
            assert_eq!(out["ok"],true);
            assert_eq!(out["frames"],json!([1,3]));
            assert_eq!(s.js("return C.scene.frame_current"),2);
            let rows=out["findings"].as_array().unwrap();
            assert_eq!(rows.len(),4,"{out}");
            let get=|kind:&str|rows.iter().find(|r|r["kind"]==kind).unwrap_or_else(||panic!("missing {kind}: {out}"));
            let buried=get("containment");
            assert_eq!(buried["intersecting_tris"],0);
            assert_eq!(buried["objects"][usize::from(reverse)],inner);
            assert_eq!(buried["a_in_b"],!reverse);
            assert_eq!(buried["b_in_a"],reverse);
            assert!((buried["depth_mm"]["max"].as_f64().unwrap()-900.).abs()<0.001);
            let clip=get("clipping");
            assert_eq!(clip["objects"],json!(["Hand","Torso"]));
            assert_eq!(clip["motion"],"appeared");
            assert_eq!(clip["frame"],3);
            assert!((clip["depth_mm"]["max"].as_f64().unwrap()-10.*cm as f64).abs()<0.001,"{clip}");
            assert!((clip["outline_mm"].as_f64().unwrap()-3200.).abs()<0.001,"{clip}");
            assert_eq!(get("uv_flipped")["objects"],json!(["Mirror"]));
            assert_eq!(get("uv_anisotropy")["objects"],json!(["Stretch"]));
            assert!((get("uv_anisotropy")["ratio"].as_f64().unwrap()-stretch as f64).abs()<1e-6);
        });
    }).property_id("P-LINT-1").seed(0x0510_1215).runs(100).check();
}

#[test]
fn lint_crops_and_strict_checks_never_gate_renders() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        let dir = tempfile::tempdir().unwrap();
        let crops = dir.path().join("crops");
        s.js(r#"
            const sc=C.scene;
            sc.render.engine='CYCLES'; sc.cycles.samples=1; sc.cycles.use_denoising=false;
            sc.render.resolution_x=160; sc.render.resolution_y=128;
            const cam=D.objects.new('Cam',D.cameras.new('Cam'));
            sc.collection.objects.link(cam); cam.location=[0,0,8]; sc.camera=cam;
            for(const [name,x,size] of [['Torso',0,2],['Badge',1.1,0.8],['Far',30,2],['FarClip',31.1,0.8]]) {
                await bpy.ops.mesh.primitive_cube_add({location:[x,0.1*x,0],size});
                C.view_layer.objects.active.name=name;
            }
            D.objects['Badge'].parent=D.objects['Torso'];
            // Place the seam on the camera-facing side of the torso.
            D.objects['Badge'].location=[1.1,0.11,0.95];
            const badge=D.objects['Badge']; badge.keyframe_insert('location',{frame:1});
            return true;
        "#);
        assert_eq!(s.js("return (await ba.scene.lint({})).findings"), json!([]));
        let result = s.ok(
            "scene.lint",
            json!({"include_static":true,"fail_on":"error","crops":crops}),
        );
        assert_eq!(result["ok"], false);
        assert_eq!(result["errors"], 1, "{result}");
        let hit = &result["findings"][0];
        assert_eq!(hit["objects"], json!(["Badge", "Torso"]));
        assert_eq!(hit["visible"], true);
        let img = image::open(hit["crop"].as_str().unwrap())
            .unwrap()
            .into_rgba8();
        assert!(img.width() < 160 && img.pixels().any(|p| p.0 == [255, 60, 30, 255]));
        assert_eq!(fs::read_dir(&crops).unwrap().count(), 1);
        let still = dir.path().join("still.png");
        let sheet = dir.path().join("sheet.png");
        s.ok("render.frame", json!({"path":still}));
        s.ok(
            "render.contact_sheet",
            json!({"path":sheet,"frames":[1,2],"tile_width":64,"tile_height":64}),
        );
        let seq = s.ok(
            "render.sequence",
            json!({"out_dir":dir.path(),"frame_start":1,"frame_end":1}),
        );
        assert_eq!(seq["frames_rendered"], 1);
        assert!(image::open(still).is_ok() && image::open(sheet).is_ok());
    });
}

#[test]
fn lint_texture_and_pose() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        s.js(r#"
            const me=D.meshes.new('Unwrapped');
            me.from_pydata([[0,0,0],[1,0,0],[0,1,0]],[],[[0,1,2]]);
            const ob=D.objects.new('NoUV',me); C.scene.collection.objects.link(ob);
            const mat=D.materials.new('Mat'); mat.use_nodes=true; me.materials.append(mat);
            const nt=mat.node_tree, tex=nt.nodes.new('ShaderNodeTexImage');
            tex.image=D.images.new('Grid',8,8);
            nt.links.new(tex.outputs['Color'],nt.nodes.get('Principled BSDF').inputs['Base Color']);
            const quad=D.objects.new("Quad",D.meshes.new("Quad")); C.scene.collection.objects.link(quad);
            quad.location=[4,0,0];
            bulk.mesh_upload({object:"Quad",positions:new Float32Array([0,0,0,1,0,0,1,1,0,0,1,0]),
                face_vertices:new Int32Array([0,1,2,3]),face_sizes:new Int32Array([4]),
                uvs:new Float32Array([0,0,1,0,1,1,0,1])});
            // The authored mesh and object transform stay constant. Only the
            // evaluated armature can produce this warning at frame two.
            const arm=D.armatures.new("RigData"), rig=D.objects.new("Rig",arm);
            C.scene.collection.objects.link(rig);
            C.view_layer.objects.active=rig; rig.select_set(true);
            await bpy.ops.object.mode_set({mode:"EDIT"},{object:rig});
            const bone=arm.edit_bones.new("Stretch");
            bone.head=[0,0,0]; bone.tail=[0,0,1];
            await bpy.ops.object.mode_set({mode:"OBJECT"},{object:rig});
            bulk.vertex_groups({object:"Quad",groups:[{name:"Stretch",weights:new Float32Array([1,1,1,1])}]});
            quad.modifiers.new("Armature","ARMATURE").object=rig;
            const pb=rig.pose.bones.get("Stretch");
            pb.keyframe_insert("scale",{frame:1});
            pb.scale=[2,1,1]; pb.keyframe_insert("scale",{frame:2});
        "#);
        let result = s.ok("scene.lint", json!({"frames":[1,2]}));
        assert_eq!(result["findings"][0]["kind"], "uv_missing", "{result}");
        assert_eq!(result["findings"][1]["kind"], "uv_anisotropy");
        assert_eq!(result["findings"][1]["first_frame"], 2);
        assert!((result["findings"][1]["ratio"].as_f64().unwrap() - 2.).abs() < 1e-6);
        let quad = json!({"objects":["Quad"],"frames":2,"fail_on":"warning"});
        assert_eq!(s.ok("scene.lint", quad)["ok"], false);
        assert_eq!(
            s.ok(
                "scene.lint",
                json!({"objects":["Quad"],"frames":2,"fail_on":"error"})
            )["ok"],
            true
        );
    });
}

#[test]
fn lint_hidden_mirror() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        s.js(r#"
            for(const [name,verts] of [['A',[[2,0,0],[4,0,0],[2,2,0]]],['B',[[-2.5,0,-1],[-2.5,0,1],[-2.5,3,0]]]]) {
                const me=D.meshes.new(name); me.from_pydata(verts,[],[[0,1,2]]);
                C.scene.collection.objects.link(D.objects.new(name,me));
            }
            const parent=D.objects.new('Parent',null); C.scene.collection.objects.link(parent);
            const a=D.objects['A']; a.parent=parent;
            a.modifiers.new('Mirror','MIRROR');
            parent.location=[10,0,0]; parent.keyframe_insert('location',{frame:1});
            parent.location=[0,0,0]; parent.keyframe_insert('location',{frame:2});
            C.scene.frame_set(1);
            parent.hide_viewport=true; a.hide_viewport=true;
        "#);
        let out = s.ok("scene.lint", json!({"frames":2,"include_static":true}));
        assert_eq!(
            s.js("return ['A','B','Parent'].map(n=>D.objects[n].hide_viewport)"),
            json!([true, false, true])
        );
        assert_eq!(out["findings"][0]["kind"], "clipping", "{out}");
        assert!((out["findings"][0]["outline_mm"].as_f64().unwrap() - 1500.).abs() < 0.01);
    });
}

#[test]
fn lint_image_vector_sources() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        s.js(r#"
            for(const [i,name] of ['UV','Generated','Object','Logo'].entries()) {
                const me=D.meshes.new(name); me.from_pydata([[0,0,0],[1,0,0],[0,1,0]],[],[[0,1,2]]);
                const ob=D.objects.new(name,me); C.scene.collection.objects.link(ob); ob.location=[2*i,0,0];
                const mat=D.materials.new(name); mat.use_nodes=true; me.materials.append(mat);
                const nt=mat.node_tree, tex=nt.nodes.new('ShaderNodeTexImage'), map=nt.nodes.new('ShaderNodeMapping');
                tex.image=D.images.new(name,8,8);
                const tc=nt.nodes.new(name==='Logo'?'ShaderNodeUVMap':'ShaderNodeTexCoord');
                if(name==='Logo') { me.uv_layers.new({name:'Base'}); tc.uv_map='Logo'; }
                nt.links.new(tc.outputs[name==='Logo'?'UV':name],map.inputs['Vector']);
                nt.links.new(map.outputs['Vector'],tex.inputs['Vector']);
                nt.links.new(tex.outputs['Color'],nt.nodes.get('Principled BSDF').inputs['Base Color']);
            }
        "#);
        let out = s.ok("scene.lint", json!({}));
        let missing: Vec<_> = out["findings"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|r| r["kind"] == "uv_missing")
            .map(|r| r["objects"][0].as_str().unwrap())
            .collect();
        assert_eq!(missing, ["Logo", "UV"], "{out}");
    });
}

#[test]
fn lint_modifier_motion() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        s.js(r#"
            for(const x of [0,1.5]) await bpy.ops.mesh.primitive_cube_add({location:[x,0.1*x,0]});
            const ob=C.view_layer.objects.active; ob.name='B';
            const target=D.objects.new('Target',null); C.scene.collection.objects.link(target);
            target.location=[0,0,4]; target.keyframe_insert('location',{frame:1});
            target.location=[0,0,0]; target.keyframe_insert('location',{frame:2});
            bulk.vertex_groups({object:'B',groups:[{name:'All',weights:new Float32Array(8).fill(1)}]});
            const hook=ob.modifiers.new('Hook','HOOK'); hook.object=target; hook.vertex_group='All'; hook.falloff_type='NONE';
            C.scene.frame_set(1);
        "#);
        let moving = s.ok("scene.lint", json!({"frames":2}));
        s.js(r#"
            const ob=D.objects['B']; ob.modifiers.clear(); ob.animation_data_create();
            ob.modifiers.new('Empty','ARMATURE');
            ob.modifiers.new('Muted','ARMATURE').show_render=false;
        "#);
        let still = s.ok("scene.lint", json!({"frames":2}));
        assert_eq!(
            (moving["errors"].as_u64(), still["errors"].as_u64()),
            (Some(1), Some(0)),
            "{moving} / {still}"
        );
    });
}

#[test]
fn lint_face_permutation() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("base.json");
        s.js("C.scene.collection.objects.link(D.objects.new('U',D.meshes.new('U')))");
        for swap in [false, true] {
            s.ok("script.run",json!({"params":{"swap":swap},"code":r#"
                const order=params.swap?[3,4,5,0,1,2]:[0,1,2,3,4,5];
                D.objects['U'].data=D.meshes.new('Reordered');
                bulk.mesh_upload({object:'U',positions:new Float32Array([0,0,0,1,0,0,0,1,0,2,0,0,3,0,0,2,1,0]),
                    face_vertices:new Int32Array(order),face_sizes:new Int32Array([3,3]),
                    uvs:new Float32Array(order.flatMap(i=>[[0,0],[0,0],[0,0],[0,0],[1,0],[0,1]][i]))});
            "#}));
            if !swap {
                assert_eq!(
                    s.ok("scene.lint", json!({"save_baseline":path}))["findings"][0]["kind"],
                    "uv_collapsed"
                );
            } else {
                assert_eq!(
                    s.ok("scene.lint", json!({"baseline":path}))["findings"],
                    json!([])
                );
            }
        }
    });
}

#[test]
fn lint_severity_promotion() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("base.json");
        s.js(r#"
            C.scene.collection.objects.link(D.objects.new('U',D.meshes.new('U')));
            bulk.mesh_upload({object:'U',positions:new Float32Array([0,0,0,1,0,0,0,1,0]),
                face_vertices:new Int32Array([0,1,2]),face_sizes:new Int32Array([3]),
                uvs:new Float32Array([0,0,2.5,0,0,1])});
        "#);
        assert_eq!(
            s.ok("scene.lint", json!({"save_baseline":path}))["warnings"],
            1
        );
        s.js("D.objects['U'].data.uv_layers.active.uv[1].vector=[2.5000009536743164,0]");
        let out = s.ok("scene.lint", json!({"baseline":path,"fail_on":"error"}));
        assert_eq!(out["ok"], false, "{out}");
        assert_eq!(out["findings"][0]["change"], "increased");
    });
}

const LINT_CAMERA: &str = r#"
    const cam=D.objects.new('Cam',D.cameras.new('Cam'));
    C.scene.collection.objects.link(cam); cam.location=[0,0,10]; C.scene.camera=cam;
    cam.data.type='ORTHO'; cam.data.ortho_scale=8;
    const r=C.scene.render; r.resolution_x=800; r.resolution_y=800; r.resolution_percentage=100;
    r.film_transparent=true; C.scene.cycles.use_denoising=false;
"#;

#[test]
fn lint_occluded_region() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        let dir = tempfile::tempdir().unwrap();
        s.js(LINT_CAMERA);
        s.js(r#"
            for(const [name,x,size] of [['A',-1.25,[1.75,1,.5]],['B',1.25,[1.75,.5,.25]]]) {
                await bpy.ops.mesh.primitive_cube_add({location:[x,0,0]});
                const ob=C.view_layer.objects.active; ob.name=name; ob.scale=size;
            }
            await bpy.ops.mesh.primitive_plane_add({size:3,location:[0,0,2]});
            C.scene.collection.objects.link(D.objects.new('U',D.meshes.new('U')));
            bulk.mesh_upload({object:'U',positions:new Float32Array([0,0,1,1,0,1,0,1,1,2,0,1,3,0,1,2,1,1]),
                face_vertices:new Int32Array([0,1,2,3,4,5]),face_sizes:new Int32Array([3,3]),
                uvs:new Float32Array([0,0,0,1,1,0,0,0,1,0,0,1])});
        "#);
        let out = s.ok(
            "scene.lint",
            json!({"objects":["A","B","U"],"include_static":true,"crops":dir.path()}),
        );
        for kind in ["clipping", "uv_flipped"] {
            let row = out["findings"]
                .as_array()
                .unwrap()
                .iter()
                .find(|r| r["kind"] == kind)
                .unwrap_or_else(|| panic!("{out}"));
            assert_eq!(row["visible"], false, "{row}");
            assert!(row["crop"].is_null());
        }
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
    });
}

#[test]
fn lint_border_crop() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        let dir = tempfile::tempdir().unwrap();
        s.js(LINT_CAMERA);
        s.js(r#"
            const r=C.scene.render; r.use_border=true; r.use_crop_to_border=true; r.border_min_x=.5;
            C.scene.collection.objects.link(D.objects.new('U',D.meshes.new('U')));
            bulk.mesh_upload({object:'U',positions:new Float32Array([1.9,-.1,0,2.1,-.1,0,2.1,.1,0,1.9,.1,0]),
                face_vertices:new Int32Array([0,1,2,3]),face_sizes:new Int32Array([4]),
                uvs:new Float32Array([0,0,0,1,1,1,1,0])});
        "#);
        let out = s.ok("scene.lint", json!({"crops":dir.path()}));
        let img = image::open(out["findings"][0]["crop"].as_str().unwrap())
            .unwrap()
            .into_rgba8();
        assert!(
            img.get_pixel(img.width() / 2, img.height() / 2).0[3] > 200,
            "{out}"
        );
    });
}

#[test]
fn lint_explicit_camera() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        s.js(LINT_CAMERA);
        s.js("await bpy.ops.mesh.primitive_cube_add({}); C.view_layer.objects.active.name='U'");
        let err = s.call("scene.lint", json!({"camera":"U"})).unwrap_err();
        assert!(err.message.contains("Not a camera object: U"), "{err:?}");
    });
}

#[test]
fn lint_baseline_budget() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("base.json");
        fs::write(&path, "prior").unwrap();
        s.js(r#"
            C.scene.collection.objects.link(D.objects.new('Grid',D.meshes.new('Grid')));
            const p=[],f=[],sizes=[],uv=[];
            for(let i=0;i<4096;i++) {
                p.push(i,0,0,i+1,0,0,i,1,0); f.push(i*3,i*3+1,i*3+2);
                sizes.push(3); uv.push(0,0,2,0,0,1);
            }
            bulk.mesh_upload({object:'Grid',positions:new Float32Array(p),face_vertices:new Int32Array(f),
                face_sizes:new Int32Array(sizes),uvs:new Float32Array(uv)});
            D.objects['Grid'].hide_viewport=true;
            C.scene.frame_set(9,{subframe:0.25});
        "#);
        let result = s.call(
            "scene.lint",
            json!({"frames":"1:65","top":0,"save_baseline":path}),
        );
        assert!(result.unwrap_err().message.contains("baseline limit"));
        assert_eq!(
            s.js("return [D.objects['Grid'].hide_viewport,C.scene.frame_current,C.scene.frame_subframe]"),
            json!([true, 9, 0.25])
        );
        assert_eq!(fs::read_to_string(path).unwrap(), "prior");
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
    });
}

#[test]
fn lint_sweep_reprojects_cached_contacts_and_uv_ties() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sweep.json");
        s.js(LINT_CAMERA);
        s.js(r#"
            const away=D.objects.new("Away",D.cameras.new("Away"));
            C.scene.collection.objects.link(away); away.location=[50,0,10];
            C.scene.timeline_markers.new("Start",{frame:1}).camera=away;
            C.scene.timeline_markers.new("End",{frame:2}).camera=D.objects["Cam"];
            for(const [name,z] of [["A",1],["B",-1]]) {
                const me=D.meshes.new(name); me.from_pydata([[-1,-1,z],[1,-1,-z],[1,1,-z],[-1,1,z]],[],[[0,1,2,3]]);
                C.scene.collection.objects.link(D.objects.new(name,me));
            }
            C.scene.collection.objects.link(D.objects.new("U",D.meshes.new("U")));
            bulk.mesh_upload({object:"U",
                positions:new Float32Array([0,2,0,1,2,0,0,3,0,10,2,0,11,2,0,10,3,0,2,2,0,3,2,0,2,3,0]),
                face_vertices:new Int32Array([0,1,2,3,4,5,6,7,8]),face_sizes:new Int32Array([3,3,3]),
                uvs:new Float32Array([0,0,2,0,0,1,0,0,3,0,0,1,0,0,3,0,0,1])});
            C.scene.frame_set(7); C.scene.camera=away;
        "#);
        let mut query = json!({"frames":"1:2","include_static":true});
        let report = s.ok("scene.lint", query.clone());
        let rows = report["findings"].as_array().unwrap();
        assert_eq!(rows.len(), 2, "{report}");
        for row in rows {
            assert_eq!(row["frame"], 2, "{row}");
            assert_eq!(row["frames_affected"], 2);
            assert_eq!(row["camera"], "Cam");
            assert_eq!(row["visible"], true);
        }
        let uv = rows.iter().find(|r| r["kind"] == "uv_anisotropy").unwrap();
        assert_eq!(uv["triangle_samples"], 6);
        assert_eq!(uv["triangle"], 2);
        query["save_baseline"] = json!(path);
        assert_eq!(s.ok("scene.lint", query), report);
        let saved: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(saved["entries"].as_array().unwrap().len(), 8);
        let diff = s.ok(
            "scene.lint",
            json!({"frames":"1:2","include_static":true,"baseline":path}),
        );
        assert_eq!(diff["findings"], json!([]));
        assert_eq!(
            s.js("return [C.scene.frame_current,C.scene.camera.name]"),
            json!([7, "Away"])
        );
    });
}

/// P-RENDER-1: import receipts cover the numbered VDB siblings before the author
/// enables sequence playback. A warm lane still checks the original files.
#[tear_pbt::test(profile = "pr")]
fn render_vdb_import() {
    property(r#gen::u32_range(2..=5), |_, n| {
        shared_engine(move |eng| {
            use ba_fluid_gpu::{gas_solver::GasVolumeFrame, vdb_writer::write_vdb_bytes};
            let mut s = Scene::new(eng);
            let dir = tempfile::tempdir().unwrap();
            let root = dir.path().canonicalize().unwrap();
            let file = |i| root.join(format!("mist_{i:04}.vdb"));
            for frame in 1..=n {
                let gas = GasVolumeFrame {
                    frame,
                    resolution: [8; 3],
                    domain_min: [0.; 3],
                    voxel_size: 0.1,
                    active_bricks: vec![],
                    total_density: 0.,
                    max_temp_k: 300.,
                    step_ms: 0.,
                };
                fs::write(file(frame), write_vdb_bytes(&gas, false).unwrap()).unwrap();
            }
            ba_commands::render_executor::install(Some(Box::new(InputLane)));
            let _reset = ResetLane;
            let other = tempfile::tempdir().unwrap();
            let denied = s
                .call(
                    "script.run",
                    json!({"root":other.path(),"params":{"file":file(1)},"code":
                "bpy.ops.object.volume_import({filepath:params.file});"}),
                )
                .unwrap_err();
            assert!(denied.message.contains("outside"), "{denied:?}");
            s.ok(
                "script.run",
                json!({"root":root,"params":{"file":file(1),"n":n},"code":r#"
                bpy.ops.object.volume_import({filepath:params.file});
                const v=D.volumes[0]; v.is_sequence=true; v.frame_duration=params.n;
            "#}),
            );
            let params = json!({"engine":"CYCLES","device":"GPU","frame":n});
            assert_eq!(s.ok("render.frame", params.clone())["sync"], "exact");
            #[cfg(unix)]
            {
                let link = file(n + 1);
                std::os::unix::fs::symlink(other.path().join("outside.vdb"), &link).unwrap();
                assert!(s.call("render.frame", params.clone()).is_err());
                fs::remove_file(link).unwrap();
            }
            fs::write(file(n), b"changed").unwrap();
            let e = s.call("render.frame", params).unwrap_err();
            assert!(e.message.contains(&format!("mist_{n:04}.vdb")), "{e:?}");
        });
    })
    .runs(3)
    .property_id("P-RENDER-1")
    .seed(0x0510_0901)
    .check();
}

/// P-RENDER-2: bake and dispatch a non-first gas frame in the same session.
#[tear_pbt::test(profile = "pr")]
fn render_gas_bake() {
    if !ba_fluid_gpu::gpu_context::gpu_available() {
        return;
    }
    property(r#gen::u32_range(1..=8), |_, start| {
        shared_engine(move |eng| {
            let mut s = Scene::new(eng);
            let dir = tempfile::tempdir().unwrap();
            let root = dir.path().canonicalize().unwrap();
            ba_commands::render_executor::install(Some(Box::new(InputLane)));
            let _reset = ResetLane;
            let result = s.ok(
                "script.run",
                json!({"root":root,"params":{"start":start},"code":r#"
                const coupled=params.start%2===0;
                const output=coupled ? {mode:"coupled",sequence_dir:"smoke",layers:["vdb"]} :
                    {mode:"gas",vdb_dir:"smoke"};
                ba.fluid.solve({...output,resolution:[16,16,16],allow_coarse:true,
                    frame_start:params.start,frames:2,output_object:"Fog",
                    gas_emitters:[{shape:{type:"sphere",center:[0,0,1],radius:0.2}}]});
                const ob=D.objects.get(coupled ? "Fog.gas" : "Fog"); if (!ob) return null;
                const v=ob.data;
                return [ob.type,v.is_sequence,v.frame_start,v.frame_duration,v.frame_offset];
            "#}),
            );
            assert_eq!(
                result["result"],
                json!(["VOLUME", true, start, 2, start - 1])
            );
            let params = json!({"engine":"CYCLES","device":"GPU","frame":start+1});
            assert_eq!(s.ok("render.frame", params.clone())["sync"], "exact");
            fs::remove_file(root.join(format!("smoke/frame_{:04}.vdb", start + 1))).unwrap();
            assert!(s.call("render.frame", params).is_err());
        });
    })
    .example(1)
    .example(2)
    .runs(2)
    .property_id("P-RENDER-2")
    .seed(0x0510_0902)
    .check();
}

/// P-RENDER-3: a keyed, uncached Ocean is portable; live physics is not.
#[tear_pbt::test(profile = "pr")]
fn render_ocean() {
    property(r#gen::u8_range(1..=8), |_, time| {
        shared_engine(move |eng| {
            let mut s = Scene::new(eng);
            ba_commands::render_executor::install(Some(Box::new(InputLane)));
            let _reset = ResetLane;
            let mode = if time%2 == 0 { "GENERATE" } else { "DISPLACE" };
            s.js(&format!(r#"
                C.scene.render.engine="CYCLES";
                const o=D.objects.new("Sea",D.meshes.new("Water")); C.scene.collection.objects.link(o);
                const m=o.modifiers.new("Waves","OCEAN"); m.geometry_mode="{mode}";
                m.time={time}; m.keyframe_insert("time",{{frame:1}});
            "#));
            let params = json!({"engine":"CYCLES","device":"GPU"});
            assert_eq!(s.ok("render.frame", params.clone())["sync"], "exact");
            ba_commands::render_export::eligible(eng).unwrap();
            s.js("D.objects.get('Sea').modifiers.new('Live','CLOTH');");
            let error = s.call("render.frame", params).unwrap_err();
            assert!(error.message.contains("CLOTH"));
            assert_eq!(ba_commands::render_export::eligible(eng), Err(ba_commands::render_export::SIMULATION));
        });
    })
    .example(2)
    .example(3)
    .runs(3)
    .property_id("P-RENDER-3")
    .seed(0x0510_0903)
    .check();
}

/// P-RENDER-4: no retry on other backends, near matches, cancellation or
/// multiple reports. The second result, including another cold miss, is final.
#[tear_pbt::test(profile = "pr")]
#[allow(clippy::result_large_err)]
fn render_metal_retry() {
    use ba_commands::handlers::render::retry_cold_metal;
    use ba_protocol::ErrorCode;
    property(r#gen::u32_range(0..=999), |_, id| {
        let message = format!(
            "Error: Metal kernel shader_eval_volume_density_{id} was not compiled for this scene\n"
        );
        for (metal, code, text, expected) in [
            (true, ErrorCode::BlenderError, message.clone(), 2),
            (false, ErrorCode::BlenderError, message.clone(), 1),
            (true, ErrorCode::InvalidState, message.clone(), 1),
            (
                true,
                ErrorCode::BlenderError,
                format!("{message}Error: device lost"),
                1,
            ),
            (
                true,
                ErrorCode::BlenderError,
                message.replace("compiled", "available"),
                1,
            ),
            (
                true,
                ErrorCode::BlenderError,
                "Metal kernel  was not compiled for this scene".into(),
                1,
            ),
        ] {
            for second in [None, Some(message.as_str()), Some("out of memory")] {
                let mut calls = 0;
                let got = retry_cold_metal(metal, || {
                    calls += 1;
                    assert!(calls <= 2);
                    if calls == 1 {
                        return Err(CommandError::new(code, text.clone()));
                    }
                    second.map_or(Ok(42), |m| {
                        Err(CommandError::new(ErrorCode::BlenderError, m))
                    })
                });
                prop_assert_eq!(calls, expected);
                prop_assert_eq!(
                    got.map_err(|e| e.message),
                    if expected == 1 {
                        Err(text.clone())
                    } else {
                        second.map_or(Ok(42), |m| Err(m.to_owned()))
                    }
                );
            }
        }
    })
    .property_id("P-RENDER-4")
    .seed(0x0510_0904)
    .check();
}

/// P-RENDER-5: either axis of a real packed image can exceed the Metal limit.
#[tear_pbt::test(profile = "pr")]
fn render_metal_texture() {
    property(r#gen::u32_range(16380..=16400), |_, n| {
        shared_engine(move |eng| {
            let mut s = Scene::new(eng);
            let dir = tempfile::tempdir().unwrap();
            for (w, h) in [(n, 2), (2, n)] {
                let file = dir.path().join("earth.png");
                image::RgbaImage::new(w, h).save(&file).unwrap();
                s.js(&format!("D.images.load({});", json!(file)));
                for packed in [false, true] {
                    if packed {
                        s.js("D.images.get('earth.png').pack();");
                    }
                    let warnings = ba_commands::render_export::metal_texture_warnings();
                    assert_eq!(warnings.len(), usize::from(n > 16384), "{warnings:?}");
                    if n > 16384 {
                        let expected = format!("earth.png ({w}x{h}) exceeds Metal 16384 px texture limit; resize to <=16384 px for Mac GPU workers");
                        assert_eq!(warnings[0], expected);
                    }
                }
                s.ok("session.reset", json!({}));
            }
        });
    })
    .example(16384)
    .example(16385)
    .example(24000)
    .runs(3)
    .property_id("P-RENDER-5")
    .seed(0x0510_0905)
    .check();
}

#[tear_pbt::test(profile = "pr")]
fn bloom_parameters() {
    let registry = ba_spec::SpecRegistry::load_all();
    let handlers = ba_commands::HandlerRegistry::new();
    property(r#gen::i32_range(-10..=110), |_, n| {
        for name in ["render.frame", "render.sequence"] {
            for (bloom, valid) in [
                (json!({"size":n}), (6..=9).contains(&n)),
                (json!({"strength":n}), (0..=100).contains(&n)),
                (json!({"threshold":n}), n >= 0),
                (json!({"glare_type":"STREAKS"}), false),
                (json!({"quality":"AUTO"}), false),
                (json!({"threshold":1e100}), false),
                (json!({"size":7.5}), false),
                (json!({"strength":true}), false),
                (json!({"mix":0}), false),
                (json!(null), false),
                (json!([n]), false),
            ] {
                let mut p = json!({"bloom":bloom});
                if name == "render.sequence" {
                    p["out_dir"] = json!("frames");
                }
                match handlers.admit(name, &p, &registry) {
                    Ok(_) => assert!(valid, "accepted {p}"),
                    Err(e) => {
                        assert!(!valid, "{p}: {e:?}");
                        assert_eq!(e.code, ba_protocol::ErrorCode::ValidationError);
                        assert!(e.message.contains("bloom") && e.fix_hint.is_some(), "{e:?}");
                    }
                }
            }
        }
    })
    .example(6)
    .example(9)
    .property_id("P-BLOOM-1")
    .seed(0xb100_0001)
    .check();
}

#[tear_pbt::test(profile = "pr")]
fn bloom_restoration() {
    let cases = r#gen::tuple((
        r#gen::u8_range(0..=3),
        r#gen::u8_range(6..=9),
        r#gen::u8_range(0..=2),
    ));
    property(cases, |_, (flags, size, q)| {
        shared_engine(move |engine| {
            let mut s = Scene::new(engine);
            let setup = r#"
                const sc=C.scene, t=D.node_groups.new('Baku Bloom','CompositorNodeTree');
                t.nodes.new('CompositorNodeRLayers').label='original';
                if(params.bound) sc.compositing_node_group=t;
                sc.render.use_compositing=params.enabled;
                sc.render.engine='CYCLES'; sc.cycles.use_denoising=false;
                const cam=D.objects.new('Cam',D.cameras.new('Cam'));
                sc.collection.objects.link(cam); sc.camera=cam;
            "#;
            s.ok("script.run", json!({"params":{"bound":flags&1!=0,"enabled":flags&2!=0},"code":setup}));
            let probe = r#"const sc=C.scene,t=D.node_groups.get('Baku Bloom');
                return [sc.compositing_node_group?.name ?? null,sc.render.use_compositing,sc.use_nodes,
                        t.users,t.nodes.length,t.nodes[0].label,D.node_groups.length,sc.frame_current,D.is_dirty]"#;
            let before = s.js(probe);
            let revision = (s.state.mirror.revision(), s.state.dirty);
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("render.png");
            let quality = ["HIGH","MEDIUM","LOW"][q as usize];
            let kind = if size % 2 == 0 {"BLOOM"} else {"FOG_GLOW"};
            let bloom = json!({"size":size,"quality":quality,"glare_type":kind});
            // Use the published file as a directory to fail after installation.
            for (out, success) in [(&path, true), (&path.join("again.png"), false)] {
                let result = s.call("render.frame", json!({"bloom":bloom,"path":out}));
                assert_eq!(result.is_ok(), success, "{result:?}");
                assert_eq!((s.state.mirror.revision(), s.state.dirty), revision);
                assert_eq!(s.js(probe), before);
            }
        });
    })
    .example((0,6,0))
    .example((1,7,1))
    .example((2,8,2))
    .example((3,9,0))
    .runs(8)
    .property_id("P-BLOOM-2")
    .seed(0xb100_0002)
    .check();
}
