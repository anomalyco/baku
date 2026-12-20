//! Native-only tests. Tear's own test binary links the daemon; never use it
//! to measure the standalone engine's footprint or attest dependency closure.
#![allow(unexpected_cfgs)]
#[cfg(not(feature = "native-bpy-mbt"))]
#[test]
fn native_bpy() {
    assert!(
        std::process::Command::new(env!("CARGO"))
            .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/.."))
            .args([
                "test",
                "--release",
                "-p",
                "ba-native-script",
                "--test",
                "mbt_bpy_native_parity"
            ])
            .status()
            .unwrap()
            .success()
    );
}

#[cfg(feature = "native-bpy-mbt")]
mod native {
    use anyhow::Result;
    use ba_native_script::{FallbackRequired, execute};
    use serde_json::{Value, json};
    use std::{fs, path::Path};

    fn run(dir: &Path, code: &str) -> Result<Value> {
        let r = execute(dir, "script.run", &json!({"root":dir,"code":code}))?;
        assert_eq!(r["libbaku_loaded"], false);
        Ok(r["result"].clone())
    }

    #[test]
    fn unsupported_calls_latch_and_discard_the_draft() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        run(
            dir,
            "bpy.ops.mesh.primitive_cube_add(); C.object.name='Original';",
        )?;
        let saved = dir.join("untouched.blend");
        fs::write(&saved, b"sentinel")?;
        let before = execute(dir, "session.info", &json!({}))?;
        let bytes = fs::read(dir.join("scene.bin"))?;
        for access in [
            "bpy.ops.gpencil.draw()",
            "C.object.modifiers.new('Unsupported','OCEAN')",
            "C.object.driver_add('location')",
            "bpy.data.worlds=[]",
            "bpy.ops['gpe'+'ncil'].draw()",
            "await import('bpy')",
        ] {
            let code = format!(
                r#"
                C.object.location.x=3;
                ba.session.save({{path:'untouched.blend'}});
                try {{ {access}; }} catch(e) {{}}
                return 123;
            "#
            );
            let err = run(dir, &code).unwrap_err();
            assert!(
                err.downcast_ref::<FallbackRequired>().is_some(),
                "{access}: {err:#}"
            );
            assert_eq!(fs::read(&saved)?, b"sentinel");
            assert_eq!(fs::read(dir.join("scene.bin"))?, bytes);
            assert_eq!(execute(dir, "session.info", &json!({}))?, before);
        }
        Ok(())
    }

    #[test]
    fn aim_and_undo_affine() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let result = run(
            tmp.path(),
            r#"
            const dir=Vector([2,-4,3]).normalized();
            const q=dir.to_track_quat('-Z','Y');
            const m=Matrix.Translation([3,-5,4]).mul(q.to_matrix().to_4x4()).mul(Matrix.Scale(2,4));
            const p=Vector([5,-8,0.25]);
            return [q.matmul(Vector([0,0,-1])).sub(dir).length,
                    m.inverted().matmul(m.matmul(p)).sub(p).length,
                    q.slerp(q,0.4).to_euler().to_matrix().matmul(Vector([0,0,-1])).sub(dir).length];
        "#,
        )?;
        for v in result.as_array().unwrap() {
            assert!(v.as_f64().unwrap() < 1e-5, "{result}");
        }
        Ok(())
    }

    #[test]
    fn live_values_and_transaction_reopen() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        let r = run(
            dir,
            r#"
            bpy.ops.mesh.primitive_cube_add({size:2});
            const cube=C.active_object;
            cube.name='Body';cube.location.x=1.25;cube.rotation_euler.z=0.3;
            const m=D.materials.new('Paint');m.use_nodes=true;
            const tree=m.node_tree, bsdf=tree.nodes.get('Principled BSDF');
            const noise=tree.nodes.new('ShaderNodeTexNoise');
            const bump=tree.nodes.new('ShaderNodeBump');
            tree.links.new(noise.outputs['Fac'],bump.inputs['Height']);
            tree.links.new(bump.outputs['Normal'],bsdf.inputs['Normal']);
            cube.data.materials.append(m);
            bpy.ops.object.light_add({type:'AREA'});
            C.object.data.energy=350;
            bpy.ops.object.camera_add({location:[0,-6,0]});
            C.scene.camera=C.object; C.object.data.lens=65;
            return [C.object.name,cube.location.x,ba.mesh.inspect({object:'Body'}).watertight];
        "#,
        )?;
        assert_eq!(r, json!(["Camera", 1.25, true]));
        let status = execute(dir, "session.info", &json!({}))?;
        assert_eq!(status["entities"], 3);
        let result = run(
            dir,
            r#"
            const cube=D.objects['Body'];
            return [cube.location.x,cube.active_material.name,C.scene.camera.data.lens,
                    D.objects.get('Light').data.energy,C.selected_objects.length];
        "#,
        )?;
        assert_eq!(result, json!([1.25, "Paint", 65, 350, 1]));
        assert_eq!(execute(dir, "session.info", &json!({}))?, status);
        Ok(())
    }

    #[test]
    fn indexed_keys_survive_restart_and_scrub() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        run(
            tmp.path(),
            r#"
            bpy.ops.object.camera_add();
            const cam=C.object;
            for(const f of [1,61]) {
                cam.location=[f,2,3];cam.keyframe_insert('location',{frame:f});
                cam.data.lens=30+f;cam.data.keyframe_insert('lens',{frame:f});
            }
        "#,
        )?;
        let result = run(
            tmp.path(),
            r#"
            const samples=[];
            for(const f of [61,31,1,31]) {
                C.scene.frame_set(f);
                samples.push([C.object.location.x,C.object.data.lens]);
            }
            return samples;
        "#,
        )?;
        assert_eq!(result, json!([[61, 91], [31, 61], [1, 31], [31, 61]]));
        Ok(())
    }
    #[test]
    fn cameras_lights_and_actions_reopen_in_blend() -> Result<()> {
        let dir = tempfile::tempdir()?;
        run(
            dir.path(),
            r#"
            for (const [name,n] of [["Key",310],["Fill",150],["Rim",60]]) {
                const data=D.lights.new(name,"AREA");
                data.energy=n;
                const ob=D.objects.new(name,data);
                C.collection.objects.link(ob);
            }
            const cam=D.objects.new("Orbit",D.cameras.new("Lens"));
            C.collection.objects.link(cam);C.scene.camera=cam;
            for(const f of [1,30,60]) {
                cam.location=[f,1,2];cam.keyframe_insert('location',{frame:f});
                cam.data.lens=40+f;cam.data.keyframe_insert('lens',{frame:f});
            }
            C.scene.frame_set(30);
            ba.session.save({path:"keyed.blend"});
        "#,
        )?;
        let raw = fs::read(dir.path().join("keyed.blend"))?;
        let file = ba_blend::Blend::parse(&raw)?;
        assert_eq!(
            file.lights().map(|l| l.energy).collect::<Vec<_>>(),
            [310., 150., 60.]
        );
        assert_eq!(file.cameras().next().unwrap().lens, 70.);
        assert_eq!(
            file.objects().find(|o| o.name == "Orbit").unwrap().loc,
            [30., 1., 2.]
        );
        let actions = file.actions().collect::<Vec<_>>();
        let curves = actions
            .iter()
            .flat_map(|a| a.all_fcurves())
            .collect::<Vec<_>>();
        assert_eq!(curves.len(), 4);
        assert!(curves.iter().all(|c| c.keys().len() == 3));
        let lens = curves.iter().find(|c| c.path() == "lens").unwrap();
        assert_eq!(lens.keys()[2].co, [60., 100.]);
        Ok(())
    }

    fn external(name: &str) -> Result<std::path::PathBuf> {
        Ok(std::path::PathBuf::from(std::env::var(name)?).canonicalize()?)
    }

    #[test]
    #[ignore = "requires original BA_BPY_MOON_JS; run optimized in isolation"]
    fn original_moon() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let source = fs::read_to_string(external("BA_BPY_MOON_JS")?)?;
        let original = "/data/home/moon/moon_blender.blend";
        assert_eq!(source.matches(original).count(), 1);
        let code = source.replacen(original, "moon.blend", 1);
        let r = run(dir.path(), &code)?;
        let mut triangles = 0;
        for name in ["highland", "maria", "rims"] {
            let m = execute(dir.path(), "mesh.inspect", &json!({"object":name}))?;
            assert_eq!(m["watertight"], true, "{name}: {m}");
            triangles += m["triangles"].as_u64().unwrap();
        }
        assert_eq!(r["tris"], triangles);
        let bytes = fs::read(dir.path().join("moon.blend"))?;
        let file = ba_blend::Blend::parse(&bytes)?;
        let mut visible = 0;
        for o in file
            .objects()
            .filter(|o| o.kind == "MESH" && !o.hide_render)
        {
            assert!(["highland", "maria", "rims"].contains(&o.name.as_str()));
            visible += 1;
        }
        assert_eq!(visible, 3);
        eprintln!("Moon: {r}");
        assert!(r["build_ms"].as_f64().unwrap() < 2500.);
        Ok(())
    }

    #[test]
    #[ignore = "requires BA_BPY_ORACLE (dev-77 ba executable) and BA_BPY_SCREEN (PNG)"]
    fn studio_differential() -> Result<()> {
        use std::{process::Command, time::Instant};
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path().canonicalize()?;
        let image = dir.join("screen.png");
        fs::copy(external("BA_BPY_SCREEN")?, &image)?;
        let source = include_str!("../../crates/ba-native-script/examples/studio.js");
        let script = dir.join("studio.js");
        fs::write(&script, source)?;
        let oracle = external("BA_BPY_ORACLE")?;
        let cli = || {
            let mut cmd = Command::new(&oracle);
            cmd.env_remove("BA_NATIVE")
                .env("BAKU_RUNTIME_DIR", dir.join("run"))
                .env("BAKU_STATE_DIR", dir.join("state"))
                .args(["--session", "bpy-parity"]);
            cmd
        };
        let version = cli().arg("--version").output()?;
        assert!(String::from_utf8_lossy(&version.stdout).contains("0.0.0-dev-77"));
        let params = |name: &str| json!({"image":image,"blend":dir.join(name)});
        let t = Instant::now();
        let out = cli()
            .arg("script")
            .arg(&script)
            .arg("--params")
            .arg(params("oracle.blend").to_string())
            .output()?;
        let daemon = t.elapsed();
        let _ = cli().args(["daemon", "stop"]).output();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let oracle: Value = serde_json::from_slice(&out.stdout)?;
        let t = Instant::now();
        let native = execute(
            &dir,
            "script.run",
            &json!({"code":source,"root":dir,"params":params("native.blend")}),
        )?;
        let elapsed = t.elapsed();
        assert_eq!(native["libbaku_loaded"], false);
        eprintln!(
            "dev-77 CLI cold launch {daemon:?}, native in-process {elapsed:?}, elapsed ratio {:.2}x",
            daemon.as_secs_f64() / elapsed.as_secs_f64()
        );
        for (i, f) in [1, 30, 60].into_iter().enumerate() {
            let a = &native["result"]["samples"][i];
            let b = &oracle["result"]["samples"][i];
            assert_eq!(a["frame"], f);
            assert_eq!(b["frame"], f);
            for name in ["camera", "phone", "screen", "title", "tagline", "key_light"] {
                for key in ["location", "rotation_euler", "scale"] {
                    for axis in 0..3 {
                        let x = a[name][key][axis].as_f64().unwrap();
                        let y = b[name][key][axis].as_f64().unwrap();
                        assert!(
                            (x - y).abs() < 1e-5,
                            "frame {f}, {name}.{key}[{axis}]: {x} vs {y}"
                        );
                    }
                }
            }
            assert_eq!(
                a["mesh_counts"], b["mesh_counts"],
                "evaluated meshes at frame {f}"
            );
        }
        // Compare the actual authored meshes after serialization. Blender's
        // vertex order is not stable across bevel implementations.
        let read_meshes =
            |name: &str| -> Result<std::collections::BTreeMap<String, Vec<[f32; 3]>>> {
                let bytes = fs::read(dir.join(name))?;
                let file = ba_blend::Blend::parse(&bytes)?;
                let mut result = std::collections::BTreeMap::new();
                for mesh in file.meshes() {
                    let mesh = mesh?;
                    if let Some(o) = file.objects().find(|o| o.data == mesh.old) {
                        result.insert(o.name, mesh.positions);
                    }
                }
                Ok(result)
            };
        let reference = read_meshes("oracle.blend")?;
        let actual = read_meshes("native.blend")?;
        for name in ["Phone", "Screen", "StudioFloor"] {
            let mut unmatched = reference[name].clone();
            for p in &actual[name] {
                let i = unmatched
                    .iter()
                    .position(|q| glam::Vec3::from_array(*q).distance((*p).into()) < 1e-5)
                    .unwrap_or_else(|| panic!("unmatched {name} vertex {p:?}"));
                unmatched.swap_remove(i);
            }
            assert!(unmatched.is_empty());
        }
        let render = |name: &str| -> Result<Value> {
            let opened = cli()
                .args(["session.open", "--path"])
                .arg(dir.join(format!("{name}.blend")))
                .output()?;
            anyhow::ensure!(
                opened.status.success(),
                "open {name}: {}",
                String::from_utf8_lossy(&opened.stderr)
            );
            let mut cmd = cli();
            cmd.args([
                "render.frame",
                "--frame",
                "30",
                "--width",
                "256",
                "--height",
                "144",
                "--engine",
                "CYCLES",
                "--device",
                "CPU",
                "--samples",
                "4",
                "--attach",
                "none",
                "--path",
            ])
            .arg(dir.join(format!("{name}.png")));
            if name == "native" {
                cmd.arg("--reference").arg(dir.join("oracle.png"));
            }
            let output = cmd.output()?;
            anyhow::ensure!(
                output.status.success(),
                "render {name}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            Ok(serde_json::from_slice(&output.stdout)?)
        };
        let images = render("oracle").and_then(|a| render("native").map(|b| (a, b)));
        let _ = cli().args(["daemon", "stop"]).output();
        let (a, b) = images?;
        assert_eq!(a["stats"]["is_blank"], false);
        assert_eq!(b["stats"]["is_blank"], false);
        let global = &b["reference"]["global"];
        eprintln!("frame 30: {global}");
        assert!(global["edge_distance_px"].as_f64().unwrap() < 2.);
        let y = &global["luma_mean"];
        assert!((y["reference"].as_f64().unwrap() - y["render"].as_f64().unwrap()).abs() < 0.01);
        Ok(())
    }
    #[test]
    fn wrapper_identity_context_and_live_reads() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let value = run(
            dir.path(),
            r#"
            bpy.ops.object.empty_add({name:"Cube"});
            async function make(){bpy.ops.mesh.primitive_cube_add();return C.object;}
            const a=await make();
            const loc=a.location;a.location=[3,4,0];loc.normalize();
            a.rotation_euler.rotate_axis("Z",0.75);
            a.scale=[2,1,1];
            const m=D.meshes.new("Geo");
            m.from_pydata([[0,0,0],[1,0,0],[0,1,0]],[],[[0,1,2]]);
            const ob=D.objects.new("Independent",m);C.collection.objects.link(ob);
            bpy.ops.object.empty_add();
            bpy.ops.object.transform_apply({rotation:false,location:false,scale:true},{object:a});
            bpy.ops.object.light_add({name:"Key"});
            bpy.ops.object.light_add({name:"Light"});
            ba.session.save({path:"devices.blend"});
            return [a.name,a.data.edges.length,a.scale.x,Math.round(loc.x*10),
                Math.round(a.rotation_euler.z*100),m.vertices.length,m.polygons.length];
        "#,
        )?;
        assert_eq!(value, json!(["Cube.001", 12, 1, 6, 75, 3, 1]));
        let bytes = fs::read(dir.path().join("devices.blend"))?;
        let file = ba_blend::Blend::parse(&bytes)?;
        assert_eq!(file.lights().count(), 2);
        Ok(())
    }

    #[test]
    fn input_bounds_and_modifier_evaluation() -> Result<()> {
        let dir = tempfile::tempdir()?;
        for params in [
            json!({"root":123,"code":"return 1;"}),
            json!({"max_heap_mb":-1,"code":"return 1;"}),
        ] {
            assert!(execute(dir.path(), "script.run", &params).is_err());
        }
        let value = run(
            dir.path(),
            r#"
            bpy.ops.mesh.primitive_cube_add();
            const a=C.object;
            a.modifiers.new("Subdivide","SUBSURF");
            const count=a.evaluated_get(C.evaluated_depsgraph_get()).data.vertices.length;
            bpy.ops.object.text_add();
            const size=C.object.dimensions.x;
            ba.session.save({path:"stack.blend"});
            return [count===26,size>0];
        "#,
        )?;
        assert_eq!(value, json!([true, true]));
        Ok(())
    }
    #[test]
    fn shader_pose_and_camera_data_channels() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        run(
            tmp.path(),
            r#"
            import { Vector as V } from "mathutils";
            bpy.ops.mesh.primitive_cube_add();
            const cube=C.object;
            const bone=cube.pose.bones["Hand"];
            const m=D.materials.new("Ink");m.use_nodes=true;
            cube.data.materials.append(m);
            const rough=m.node_tree.nodes["Principled BSDF"].inputs["Roughness"];
            bpy.ops.object.camera_add();
            const cam=C.object.data;
            cam.dof.use_dof=true;
            bpy.ops.object.light_add({type:"POINT"});
            const light=C.object.data;
            for(const f of [1,11]){
                bone.location=V([f,2,3]);bone.keyframe_insert("location",{frame:f});
                rough.default_value=f/16;rough.keyframe_insert("default_value",{frame:f});
                cam.dof.focus_distance=f;cam.keyframe_insert("dof.focus_distance",{frame:f});
                light.energy=f*100;light.keyframe_insert("energy",{frame:f});
            }
        "#,
        )?;
        let result = run(
            tmp.path(),
            r#"
            C.scene.frame_set(6);
            const shader=D.materials.get("Ink").node_tree.nodes["Principled BSDF"];
            return [D.objects["Cube"].pose.bones["Hand"].location[0],shader.inputs["Roughness"].default_value,
                    C.scene.camera.data.dof.focus_distance,C.object.data.energy];
        "#,
        )?;
        assert_eq!(result, json!([6, 0.375, 6, 600]));
        Ok(())
    }
}
