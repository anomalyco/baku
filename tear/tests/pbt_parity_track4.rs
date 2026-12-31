//! P-PC-10..13. Track 4 modifier/rig/GLB/shader parity; no Blender runtime.
#![allow(unexpected_cfgs)]
#[cfg(not(feature = "standalone-mbt"))]
#[test]
fn parity_track4() {
    assert!(
        std::process::Command::new(env!("CARGO"))
            .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/.."))
            .args([
                "test",
                "--locked",
                "--release",
                "-p",
                "ba-core",
                "--test",
                "pbt_parity_track4"
            ])
            .status()
            .unwrap()
            .success()
    );
}

#[cfg(feature = "standalone-mbt")]
mod track4 {
    use anyhow::{Context, Result, ensure};
    use ba_core::{
        SceneStore, blend_bridge::BlendSidecar, blend_bridge::load_blend_to_store, scene,
    };
    use ba_data_abi::scene_graph::{Id, MaterialGraph, Mesh, Scene, shader::Value};
    use std::fs;

    const CASES: usize = 1024;

    struct Rng(u32);
    impl Rng {
        fn next(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            self.0
        }
        fn unit(&mut self) -> f32 {
            (self.next() >> 8) as f32 / 16777216.
        }
    }

    fn import_bytes(bytes: &[u8]) -> Result<(Scene, BlendSidecar, ba_data_abi::scene_graph::H)> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("case.blend");
        fs::write(&path, bytes)?;
        let mut store = SceneStore::new(Scene::default().build()?);
        let loaded = load_blend_to_store(path, &mut store)?;
        Ok((
            scene::rebuild(&store.head())?,
            loaded.sidecar,
            store.head().root(),
        ))
    }

    fn id(n: u32) -> Id {
        let mut id = [0; 16];
        id[..4].copy_from_slice(&n.to_le_bytes());
        id
    }

    /// P-PC-13: varied Principled/emission/world/light lowering is finite,
    /// exact, deterministic and rejects cycles/non-finite input.
    #[test]
    fn shader_lighting_world() -> Result<()> {
        use ba_data_abi::blend::{Compression, writer};
        let mut rng = Rng(0x13_5a_7e_31);
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("lighting.blend");
        for i in 0..CASES {
            let color = [rng.unit(), rng.unit(), rng.unit()];
            let emission = [rng.unit(), rng.unit(), rng.unit()];
            let world = [rng.unit(), rng.unit(), rng.unit()];
            let light = [rng.unit(), rng.unit(), rng.unit()];
            let shader = writer::Shader {
                name: format!("Mat{i}"),
                base_color: [color[0], color[1], color[2], 0.25 + 0.75 * rng.unit()],
                roughness: rng.unit(),
                metallic: rng.unit(),
                emission_color: emission,
                emission_strength: 20. * rng.unit(),
                transmission: rng.unit(),
                bump_strength: rng.unit(),
                noise_scale: 0.5 + 20. * rng.unit(),
            };
            let energy = 1000. * rng.unit();
            let scene = writer::Scene {
                materials: vec![shader.clone()],
                world_color: world,
                light_color: light,
                energy,
                ..Default::default()
            };
            let bytes = scene.encode(Compression::Raw)?;
            fs::write(&path, &bytes)?;
            let mut store = SceneStore::new(Scene::default().build()?);
            load_blend_to_store(&path, &mut store)?;
            let root_a = store.head().root();
            let s = scene::rebuild(&store.head())?;
            assert_eq!(s.materials.len(), 1, "trial {i}");
            let graph = s.materials.values().next().unwrap();
            for node in graph.nodes.values() {
                for value in node.params.values() {
                    match value {
                        Value::F32(v) => ensure!(v.is_finite(), "non-finite shader scalar"),
                        Value::F2(v) => ensure!(v.iter().all(|x| x.is_finite())),
                        Value::F3(v) => ensure!(v.iter().all(|x| x.is_finite())),
                        _ => {}
                    }
                }
            }
            let bsdf = graph
                .nodes
                .values()
                .find(|n| n.ty == "principled_bsdf")
                .context("missing principled")?;
            assert_eq!(bsdf.params["base_color"], Value::F3(color));
            assert_eq!(bsdf.params["roughness"], Value::F32(shader.roughness));
            assert_eq!(bsdf.params["metallic"], Value::F32(shader.metallic));
            assert_eq!(bsdf.params["emission_color"], Value::F3(emission));
            assert_eq!(
                bsdf.params["emission_strength"],
                Value::F32(shader.emission_strength)
            );
            assert_eq!(bsdf.params["transmission"], Value::F32(shader.transmission));
            let noise = graph
                .nodes
                .values()
                .find(|n| n.ty == "noise_texture")
                .context("missing noise")?;
            assert_eq!(noise.params["scale"], Value::F32(shader.noise_scale));
            let bump = graph
                .nodes
                .values()
                .find(|n| n.ty == "bump")
                .context("missing bump")?;
            assert_eq!(bump.params["strength"], Value::F32(shader.bump_strength));

            let light_graph = s.lights.values().next().context("missing light")?;
            assert_eq!(light_graph.rgb, light);
            assert!(light_graph.energy.is_finite() && light_graph.energy >= 0.);
            assert_eq!(s.world.strength, 1.0);
            let world_bytes = s
                .resources
                .bytes(s.world.shader)
                .context("missing world shader bytes")?;
            let strings = s
                .resources
                .bytes(world_bytes[32..64].try_into()?)
                .context("missing world strings")?;
            let world_graph = MaterialGraph::decode(world_bytes, strings)?;
            let bg = world_graph
                .nodes
                .values()
                .find(|n| n.ty == "background_shader")
                .context("missing background")?;
            assert_eq!(bg.params["color"], Value::F3(world));
            assert_eq!(bg.params["strength"], Value::F32(1.));

            // Order-independent canonical encoding is byte-deterministic.
            let (g1, s1) = graph.encode()?;
            let (g2, s2) = graph.encode()?;
            assert_eq!(g1, g2);
            assert_eq!(s1, s2);
            assert_eq!(root_a, import_bytes(&bytes)?.2);

            // Reject a cycle: material output must stay acyclic.
            let mut cyclic = graph.clone();
            let bump_id = *cyclic.nodes.iter().find(|(_, n)| n.ty == "bump").unwrap().0;
            cyclic
                .nodes
                .get_mut(&bump_id)
                .unwrap()
                .params
                .remove("normal");
            cyclic.links.push(ba_data_abi::scene_graph::shader::Link {
                src: bump_id,
                out: "normal",
                dst: bump_id,
                inlet: "normal",
            });
            assert!(cyclic.encode().is_err(), "cycle accepted");
        }
        // Non-finite parameters never reach the encoder.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let scene = writer::Scene {
                materials: vec![writer::Shader {
                    roughness: bad,
                    ..Default::default()
                }],
                ..Default::default()
            };
            assert!(scene.encode(Compression::Raw).is_err());
        }
        Ok(())
    }

    fn glb_parts(bytes: &[u8]) -> Result<(serde_json::Value, Vec<u8>)> {
        ensure!(bytes.len() >= 20 && &bytes[..4] == b"glTF", "bad magic");
        ensure!(
            u32::from_le_bytes(bytes[4..8].try_into()?) == 2,
            "bad version"
        );
        let total = u32::from_le_bytes(bytes[8..12].try_into()?) as usize;
        ensure!(total == bytes.len(), "length mismatch");
        let jlen = u32::from_le_bytes(bytes[12..16].try_into()?) as usize;
        ensure!(
            &bytes[16..20] == b"JSON" && jlen.is_multiple_of(4),
            "bad JSON chunk"
        );
        let json: serde_json::Value = serde_json::from_slice(&bytes[20..20 + jlen])?;
        let rest = &bytes[20 + jlen..];
        let bin = if rest.is_empty() {
            Vec::new()
        } else {
            ensure!(rest.len() >= 8 && &rest[4..8] == b"BIN\0", "bad BIN chunk");
            let blen = u32::from_le_bytes(rest[..4].try_into()?) as usize;
            ensure!(
                blen.is_multiple_of(4) && rest.len() == 8 + blen,
                "bad BIN length"
            );
            rest[8..].to_vec()
        };
        if let Some(buffers) = json["buffers"].as_array() {
            ensure!(buffers.len() == 1, "expected one buffer");
            ensure!(
                buffers[0]["byteLength"].as_u64() == Some(bin.len() as u64),
                "buffer length"
            );
        } else {
            ensure!(bin.is_empty(), "unexpected BIN payload");
        }
        Ok((json, bin))
    }

    fn floats(
        json: &serde_json::Value,
        bin: &[u8],
        index: usize,
        components: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let a = &json["accessors"][index];
        ensure!(a["componentType"].as_u64() == Some(5126), "float accessor");
        let view_index = a["bufferView"].as_u64().context("view")? as usize;
        let view = &json["bufferViews"][view_index];
        let offset = view["byteOffset"].as_u64().unwrap_or(0) as usize;
        let len = view["byteLength"].as_u64().context("view len")? as usize;
        let start = offset + a["byteOffset"].as_u64().unwrap_or(0) as usize;
        ensure!(
            start.checked_add(len).is_some_and(|e| e <= bin.len()),
            "view range"
        );
        let count = a["count"].as_u64().context("count")? as usize;
        ensure!(len == count * components * 4, "accessor stride");
        let values = &bin[start..start + len];
        let mut out = Vec::with_capacity(count);
        for chunk in values.chunks_exact(components * 4) {
            let mut v = Vec::with_capacity(components);
            for c in chunk.as_chunks::<4>().0 {
                let x = f32::from_le_bytes(*c);
                ensure!(x.is_finite(), "non-finite GLB attribute");
                v.push(x);
            }
            out.push(v);
        }
        Ok(out)
    }

    fn uint_accessor(json: &serde_json::Value, bin: &[u8], index: usize) -> Result<Vec<u32>> {
        let a = &json["accessors"][index];
        ensure!(a["componentType"].as_u64() == Some(5125), "index type");
        ensure!(a["type"].as_str() == Some("SCALAR"), "index type scalar");
        let view = &json["bufferViews"][a["bufferView"].as_u64().context("view")? as usize];
        let start = view["byteOffset"].as_u64().unwrap_or(0) as usize;
        let len = view["byteLength"].as_u64().context("len")? as usize;
        let count = a["count"].as_u64().context("count")? as usize;
        ensure!(len == count * 4, "index stride");
        ensure!(start + len <= bin.len(), "index range");
        Ok(bin[start..start + len]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect())
    }

    /// P-PC-12: evaluated BSG1 scene exported to native GLB. Every trial checks
    /// valid GLB structure, exact world-space bounds and mirror winding, UVs,
    /// normals, multi-material partition and byte determinism.
    #[test]
    fn native_glb_evaluated() -> Result<()> {
        use glam::{DMat3, DVec3};
        let dir = tempfile::tempdir()?;
        let path_a = dir.path().join("a.glb");
        let path_b = dir.path().join("b.glb");
        let mut rng = Rng(0x12_6c_62_61);
        let mut seen_positive = 0usize;
        let mut seen_mirrored = 0usize;
        for trial in 0..CASES {
            let mut scene = Scene::default();
            let color_a = [rng.unit(), rng.unit(), rng.unit()];
            let color_b = [rng.unit(), rng.unit(), rng.unit()];
            let mat_a = id(1);
            let mat_b = id(2);
            let mut a = MaterialGraph::principled(color_a);
            a.nodes
                .get_mut(&1)
                .unwrap()
                .params
                .insert("roughness", Value::F32(rng.unit()));
            a.nodes
                .get_mut(&1)
                .unwrap()
                .params
                .insert("metallic", Value::F32(rng.unit()));
            scene.materials.insert(mat_a, a);
            scene
                .materials
                .insert(mat_b, MaterialGraph::principled(color_b));

            // A non-planar-ish wedge quad split into two triangles with a
            // shared vertex normal, deliberate UV seam and two materials.
            let base = [
                [
                    rng.unit() * 2. - 1.,
                    rng.unit() * 2. - 1.,
                    rng.unit() * 2. - 1.,
                ],
                [
                    rng.unit() * 2. - 1.,
                    rng.unit() * 2. - 1.,
                    rng.unit() * 2. - 1.,
                ],
                [
                    rng.unit() * 2. - 1.,
                    rng.unit() * 2. - 1.,
                    rng.unit() * 2. - 1.,
                ],
                [
                    rng.unit() * 2. - 1.,
                    rng.unit() * 2. - 1.,
                    rng.unit() * 2. - 1.,
                ],
            ];
            let uv = [
                [rng.unit(), rng.unit()],
                [rng.unit(), rng.unit()],
                [rng.unit(), rng.unit()],
                [rng.unit(), rng.unit()],
                [rng.unit(), rng.unit()],
                [rng.unit(), rng.unit()],
            ];
            let normals = [
                [
                    rng.unit() * 2. - 1.,
                    rng.unit() * 2. - 1.,
                    rng.unit() * 2. - 1.,
                ],
                [
                    rng.unit() * 2. - 1.,
                    rng.unit() * 2. - 1.,
                    rng.unit() * 2. - 1.,
                ],
                [
                    rng.unit() * 2. - 1.,
                    rng.unit() * 2. - 1.,
                    rng.unit() * 2. - 1.,
                ],
                [
                    rng.unit() * 2. - 1.,
                    rng.unit() * 2. - 1.,
                    rng.unit() * 2. - 1.,
                ],
            ];
            let mesh_normals: Vec<[f32; 3]> = normals
                .iter()
                .map(|n| {
                    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-3);
                    [n[0] / len, n[1] / len, n[2] / len]
                })
                .collect();

            let mesh_id = id(0x50);
            let mesh = Mesh {
                positions: base.to_vec(),
                indices: vec![[0, 1, 2], [0, 2, 3]],
                normals: mesh_normals.clone(),
                corner_normals: false,
                uv: uv.to_vec(),
                tri_material: vec![0, 1],
                tri_flags: vec![1, 1],
                slots: vec![mat_a, mat_b],
                ..Default::default()
            };
            scene.meshes.insert(mesh_id, mesh);

            let make_affine = |negative: bool, yaw: f32, rng: &mut Rng| -> ([f32; 12], DMat3) {
                let (s, c) = yaw.sin_cos();
                let rot = DMat3::from_cols(
                    DVec3::new(c as f64, s as f64, 0.),
                    DVec3::new(-s as f64, c as f64, 0.),
                    DVec3::new(0., 0., 1.),
                );
                let sx = (0.25 + rng.unit() * 1.5) * if negative { -1. } else { 1. };
                let sy = 0.25 + rng.unit() * 1.5;
                let sz = 0.25 + rng.unit() * 1.5;
                let scale = DMat3::from_diagonal(DVec3::new(sx as f64, sy as f64, sz as f64));
                let linear = rot * scale;
                let t = DVec3::new(
                    f64::from(rng.unit() * 4. - 2.),
                    f64::from(rng.unit() * 4. - 2.),
                    f64::from(rng.unit() * 4. - 2.),
                );
                let affine = [
                    linear.x_axis.x as f32,
                    linear.y_axis.x as f32,
                    linear.z_axis.x as f32,
                    t.x as f32,
                    linear.x_axis.y as f32,
                    linear.y_axis.y as f32,
                    linear.z_axis.y as f32,
                    t.y as f32,
                    linear.x_axis.z as f32,
                    linear.y_axis.z as f32,
                    linear.z_axis.z as f32,
                    t.z as f32,
                ];
                (affine, linear)
            };

            let mut expected_entities = Vec::new();
            for (j, negative) in [(0usize, false), (1usize, true)] {
                let eid = id(0x900 + trial as u32 * 2 + j as u32);
                let (affine, _) =
                    make_affine(negative, rng.unit() * std::f32::consts::TAU, &mut rng);
                let mut entity = ba_data_abi::scene_graph::Entity::new(eid);
                entity.geometry = mesh_id;
                entity.transform = affine;
                let name = format!("obj{trial}_{j}");
                entity.name = scene.resources.string(&name)?;
                scene.entities.insert(eid, entity);
                let cols = [
                    DVec3::new(affine[0] as f64, affine[8] as f64, -(affine[4] as f64)),
                    DVec3::new(affine[1] as f64, affine[9] as f64, -(affine[5] as f64)),
                    DVec3::new(affine[2] as f64, affine[10] as f64, -(affine[6] as f64)),
                ];
                let gltf_linear = DMat3::from_cols(cols[0], cols[1], cols[2]);
                let trans = DVec3::new(affine[3] as f64, affine[11] as f64, -(affine[7] as f64));
                let det = gltf_linear.determinant();
                if det < 0. {
                    seen_mirrored += 1;
                } else {
                    seen_positive += 1;
                }
                let normal_xf = gltf_linear.inverse().transpose();
                expected_entities.push((eid, gltf_linear, trans, det, normal_xf, name));
            }

            let scene = scene::rebuild(&scene.build()?)?;
            ba_core::glb::write(&scene, &path_a)?;
            ba_core::glb::write(&scene, &path_b)?;
            let bytes_a = fs::read(&path_a)?;
            let bytes_b = fs::read(&path_b)?;
            ensure!(
                bytes_a == bytes_b,
                "GLB output is not deterministic on trial {trial}"
            );
            let (json, bin) = glb_parts(&bytes_a)?;
            ensure!(
                json["asset"]["version"].as_str() == Some("2.0"),
                "asset version"
            );
            let nodes = json["nodes"].as_array().context("nodes")?;
            ensure!(nodes.len() == expected_entities.len(), "node count");
            let meshes = json["meshes"].as_array().context("meshes")?;
            ensure!(meshes.len() == expected_entities.len(), "mesh count");
            let materials = json["materials"].as_array().context("materials")?;
            ensure!(materials.len() == 2, "material count");
            for node in nodes {
                let eid = expected_entities
                    .iter()
                    .find(|(_, _, _, _, _, name)| node["name"].as_str() == Some(name.as_str()))
                    .map(|(e, ..)| *e)
                    .context("missing node name")?;
                let expected = expected_entities.iter().find(|(e, ..)| *e == eid).unwrap();
                let (_, linear, trans, det, normal_xf, _) = expected;
                let mesh_index = node["mesh"].as_u64().context("node mesh")? as usize;
                let prims = meshes[mesh_index]["primitives"]
                    .as_array()
                    .context("primitives")?;
                ensure!(prims.len() == 2, "multi-material primitive count");
                let mut material_tris = [0usize; 2];
                let mut min = [f64::INFINITY; 3];
                let mut max = [f64::NEG_INFINITY; 3];
                let mut total_verts = 0usize;
                for prim in prims {
                    let attrs = &prim["attributes"];
                    let pos_acc = attrs["POSITION"].as_u64().context("position")? as usize;
                    let norm_acc = attrs["NORMAL"].as_u64().context("normal")? as usize;
                    let uv_acc = attrs["TEXCOORD_0"].as_u64().context("uv")? as usize;
                    let idx_acc = prim["indices"].as_u64().context("indices")? as usize;
                    let positions = floats(&json, &bin, pos_acc, 3)?;
                    let normal_values = floats(&json, &bin, norm_acc, 3)?;
                    let uvs = floats(&json, &bin, uv_acc, 2)?;
                    let indices = uint_accessor(&json, &bin, idx_acc)?;
                    ensure!(
                        !positions.is_empty() && positions.len() == normal_values.len(),
                        "normal count"
                    );
                    ensure!(positions.len() == uvs.len(), "uv count");
                    ensure!(
                        indices.len() % 3 == 0 && !indices.is_empty(),
                        "triangle indices"
                    );
                    let accessor = &json["accessors"][pos_acc];
                    let declared_min = accessor["min"].as_array().context("min")?;
                    let declared_max = accessor["max"].as_array().context("max")?;
                    let mut actual_min = [f32::INFINITY; 3];
                    let mut actual_max = [f32::NEG_INFINITY; 3];
                    for p in &positions {
                        for k in 0..3 {
                            actual_min[k] = actual_min[k].min(p[k]);
                            actual_max[k] = actual_max[k].max(p[k]);
                            min[k] = min[k].min(p[k] as f64);
                            max[k] = max[k].max(p[k] as f64);
                        }
                    }
                    for k in 0..3 {
                        ensure!(
                            (declared_min[k].as_f64().unwrap() - actual_min[k] as f64).abs() < 1e-6,
                            "min bound"
                        );
                        ensure!(
                            (declared_max[k].as_f64().unwrap() - actual_max[k] as f64).abs() < 1e-6,
                            "max bound"
                        );
                    }
                    for n in &normal_values {
                        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                        ensure!((len - 1.).abs() < 2e-3, "unit normal");
                    }
                    let mat_idx = prim["material"].as_u64().context("primitive material")? as usize;
                    let mat = &materials[mat_idx];
                    let factor = mat["pbrMetallicRoughness"]["baseColorFactor"]
                        .as_array()
                        .context("baseColorFactor")?;
                    let expect = if mat_idx == 0 { color_a } else { color_b };
                    for k in 0..3 {
                        ensure!(
                            (factor[k].as_f64().unwrap() - expect[k] as f64).abs() < 1e-6,
                            "material color"
                        );
                    }
                    let mut tri_count = 0usize;
                    for tri in indices.as_chunks::<3>().0 {
                        tri_count += 1;
                        for &idx in tri {
                            ensure!((idx as usize) < positions.len(), "index range");
                        }
                        total_verts += positions.len();
                    }
                    ensure!(
                        material_tris[mat_idx] == 0 && tri_count == 1,
                        "material triangle partition"
                    );
                    material_tris[mat_idx] = tri_count;
                }
                ensure!(material_tris == [1, 1], "both materials used");
                // Reconstruct expected world-space triangles and compare
                // winding, UVs and normals against the material partition.
                let expected_for = |which: usize| {
                    let order = if which == 0 {
                        [0usize, 1, 2]
                    } else {
                        [0, 2, 3]
                    };
                    let mut positions: [[f32; 3]; 3] = Default::default();
                    let mut uvs: [[f32; 2]; 3] = Default::default();
                    let mut normals: [[f32; 3]; 3] = Default::default();
                    for corner in 0..3usize {
                        let vertex = order[corner];
                        let p = base[vertex];
                        let world =
                            *linear * DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64) + *trans;
                        positions[corner] = world.as_vec3().to_array();
                        let uv_corner = if which == 0 { corner } else { 3 + corner };
                        uvs[corner] = [uv[uv_corner][0], 1. - uv[uv_corner][1]];
                        let n = *normal_xf * DVec3::from_array(mesh_normals[vertex].map(f64::from));
                        normals[corner] = n
                            .try_normalize()
                            .map_or([0., 1., 0.], |n| n.as_vec3().to_array());
                    }
                    if *det < 0. {
                        positions.swap(1, 2);
                        uvs.swap(1, 2);
                        normals.swap(1, 2);
                    }
                    (positions, uvs, normals)
                };
                for prim in prims {
                    let mat_idx = prim["material"].as_u64().context("primitive material")? as usize;
                    ensure!(mat_idx < 2, "material index range");
                    let positions = floats(
                        &json,
                        &bin,
                        prim["attributes"]["POSITION"].as_u64().unwrap() as usize,
                        3,
                    )?;
                    let uvs = floats(
                        &json,
                        &bin,
                        prim["attributes"]["TEXCOORD_0"].as_u64().unwrap() as usize,
                        2,
                    )?;
                    let normals = floats(
                        &json,
                        &bin,
                        prim["attributes"]["NORMAL"].as_u64().unwrap() as usize,
                        3,
                    )?;
                    let indices =
                        uint_accessor(&json, &bin, prim["indices"].as_u64().unwrap() as usize)?;
                    ensure!(indices.len() == 3, "one triangle per material");
                    let (ep, euv, en) = expected_for(mat_idx);
                    for corner in 0..3usize {
                        let idx = indices[corner] as usize;
                        for k in 0..3 {
                            ensure!(
                                (positions[idx][k] as f64 - ep[corner][k] as f64).abs() < 2e-5,
                                "world position mismatch"
                            );
                            ensure!(
                                (normals[idx][k] as f64 - en[corner][k] as f64).abs() < 2e-3,
                                "normal mismatch"
                            );
                        }
                        for k in 0..2 {
                            ensure!(
                                (uvs[idx][k] - euv[corner][k]).abs() < 1e-5,
                                "UV mismatch: {:?} vs {:?}",
                                uvs[idx],
                                euv[corner]
                            );
                        }
                    }
                }
                assert_eq!(total_verts, 6);
            }
        }
        assert!(seen_positive > 0 && seen_mirrored > 0, "vacuity");
        Ok(())
    }

    const TRACK: &[u8] = include_bytes!("../../crates/ba-core/tests/fixtures/eval/track4.blend");
    const LIBRARY: &[u8] = include_bytes!("../../crates/ba-core/tests/fixtures/eval/eval.blend");

    fn patch(file: &mut ba_data_abi::blend::Blend<'_>, old: u64, key: &str, bytes: &[u8]) -> Result<()> {
        let field = file
            .get(old)
            .context("block")?
            .field(key)
            .context("field")?;
        let start = field.offset();
        assert_eq!(bytes.len(), field.bytes().len());
        file.data_mut(old)?[start..start + bytes.len()].copy_from_slice(bytes);
        Ok(())
    }

    fn closed_volume(mesh: &Mesh) -> f64 {
        use glam::DVec3;
        let mut sides = std::collections::HashMap::new();
        let mut volume = 0.;
        for tri in &mesh.indices {
            let [a, b, c] =
                tri.map(|v| DVec3::from_array(mesh.positions[v as usize].map(f64::from)));
            assert!((b - a).cross(c - a).length_squared() > 1e-18);
            volume += a.dot(b.cross(c)) / 6.;
            for i in 0..3 {
                let (u, v) = (tri[i], tri[(i + 1) % 3]);
                let e = sides.entry((u.min(v), u.max(v))).or_insert((0, 0));
                e.0 += 1;
                e.1 += if u < v { 1 } else { -1 };
            }
        }
        assert!(!sides.is_empty() && sides.values().all(|&e| e == (2, 0)));
        assert!(mesh.normals.iter().flatten().all(|n| n.is_finite()));
        volume
    }

    /// P-PC-10: cut before copying. Reversing those operations would
    /// remove just one cavity, so signed volume distinguishes the stacks.
    #[test]
    fn modifier_stack_selective_boolean() -> Result<()> {
        let mut b = ba_data_abi::blend::Blend::parse(TRACK)?;
        let array = b.objects().find(|o| o.name == "Hollow").unwrap().modifiers[1].old;
        let bevel = b.objects().find(|o| o.name == "Rim").unwrap().modifiers[0].old;
        for i in 0..CASES {
            let n = (2 + i % 4) as i32;
            let width = 0.01 + 0.06 * i as f32 / CASES as f32;
            patch(&mut b, array, "count", &n.to_le_bytes())?;
            patch(&mut b, bevel, "value", &width.to_le_bytes())?;
            let (s, sidecar, root) = import_bytes(b.as_bytes())?;
            let mesh = |name| &s.meshes[&s.entities[&sidecar.object_id(name).unwrap()].geometry];
            let hollow = mesh("Hollow");
            assert_eq!(hollow.indices.len(), 24 * n as usize);
            assert!((closed_volume(hollow) - f64::from(n) * (8. - 0.125)).abs() < 1e-5);
            let max = hollow
                .positions
                .iter()
                .map(|p| p[0])
                .fold(f32::NEG_INFINITY, f32::max);
            assert_eq!(max, 1. + 3. * (n - 1) as f32);
            let rim = mesh("Rim");
            assert_eq!(rim.positions.len(), 128);
            assert_eq!(rim.indices.len(), 252);
            assert!(closed_volume(rim) > 6.);
            assert!(
                rim.positions
                    .iter()
                    .any(|p| (p[2] - (1. - width)).abs() < 1e-5)
            );
            assert_eq!(root, import_bytes(b.as_bytes())?.2);
        }
        Ok(())
    }

    /// P-PC-11: the local rig animates a library mesh. Vary the library
    /// shape and the saved subframe independently across the clamp.
    #[test]
    fn saved_rig_shape_constraint_linked() -> Result<()> {
        let mut b = ba_data_abi::blend::Blend::parse(TRACK)?;
        let mut lib = ba_data_abi::blend::Blend::parse(LIBRARY)?;
        let key = lib
            .ids("KE")
            .find_map(|k| k.list("block").find(|v| v.string("name") == "Lift"))
            .context("Lift key")?
            .old();
        let sc = b.ids("SC").next().unwrap().old();
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("main.blend");
        let skin = b.objects().find(|o| o.name == "Skin").unwrap();
        assert_eq!(b.get(skin.data).unwrap().ty(), "ID");
        for i in 0..CASES {
            let shape = (i * 53 % CASES) as f32 / CASES as f32;
            let frame = 1 + (i % 2) as i32;
            let sub = (i * 29 % CASES) as f32 / CASES as f32;
            patch(&mut b, sc, "r.cfra", &frame.to_le_bytes())?;
            patch(&mut b, sc, "r.subframe", &sub.to_le_bytes())?;
            patch(&mut lib, key, "curval", &shape.to_le_bytes())?;
            fs::write(dir.path().join("eval.blend"), lib.as_bytes())?;
            fs::write(&path, b.as_bytes())?;
            let mut store = SceneStore::new(Scene::default().build()?);
            let sidecar = load_blend_to_store(&path, &mut store)?.sidecar;
            let s = scene::rebuild(&store.head())?;
            let x = (frame as f32 + sub - 1.).min(1.25);
            let tip = s.entities[&sidecar.object_id("Tip").unwrap()].transform;
            assert!((tip[3] - x).abs() < 1e-5);
            assert_eq!([tip[7], tip[11]], [1., 0.]);
            let skin = &s.meshes[&s.entities[&sidecar.object_id("Skin").unwrap()].geometry];
            assert_eq!(skin.positions.len(), 3);
            for (p, expected) in
                skin.positions
                    .iter()
                    .zip([[x, 0., shape], [1. + x, 0., shape], [x, 1., shape]])
            {
                assert!(
                    glam::Vec3::from(*p).abs_diff_eq(expected.into(), 1e-5),
                    "{p:?} vs {expected:?}"
                );
            }
            assert!(!skin.normals.is_empty() && skin.normals.iter().all(|n| *n == [0., 0., 1.]));
        }
        Ok(())
    }
}
