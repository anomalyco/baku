//! P-OB-9..10: native asset exchange and library loading, image saves and
//! measurements, and the texture tools, with no engine library in the path.
//! Registered in ba-commands as well as the isolated Tear workspace.
#![allow(unexpected_cfgs)]
#[cfg(not(feature = "test-hooks"))]
#[test]
fn native_asset_properties() {
    assert!(
        std::process::Command::new(env!("CARGO"))
            .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/.."))
            .args([
                "test",
                "--locked",
                "-p",
                "ba-commands",
                "--test",
                "pbt_oblit_pr5b"
            ])
            .status()
            .unwrap()
            .success()
    );
}

#[cfg(feature = "test-hooks")]
mod native {
    use ba_commands::native_assets_ops::{
        self as ops, NativeContext,
        files::DirectFiles,
        model::{Mesh, Model},
        scene::{self, BuildOptions, Selection},
    };
    use ba_core::dom::{
        Kind, NativeEngine,
        media::{ImagePixels, decode_image_pixels},
    };
    use ba_protocol::{CommandError, ErrorCode};
    use ba_spec::{SpecRegistry, validate_params};
    use glam::{EulerRot, Mat4, Quat, Vec3};
    use serde_json::{Value, json};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicUsize, Ordering};

    const TRIALS: usize = 1024;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: u32) -> u32 {
            (self.next() >> 33) as u32 % n
        }
        fn unit(&mut self) -> f32 {
            self.below(1 << 16) as f32 / 65535.0
        }
    }

    /// Run every trial once, each in its own directory, across a few lanes.
    fn cases(test: impl Fn(usize, &mut Rng, &Path) + Sync) {
        let lanes = std::thread::available_parallelism().map_or(2, |n| n.get().clamp(2, 16));
        let done = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for lane in 0..lanes {
                let (test, done) = (&test, &done);
                scope.spawn(move || {
                    let root = tempfile::tempdir().unwrap();
                    for i in (lane..TRIALS).step_by(lanes) {
                        let seed = (i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
                        let dir = root.path().join(i.to_string());
                        std::fs::create_dir(&dir).unwrap();
                        let outcome =
                            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                test(i, &mut Rng(seed), &dir)
                            }));
                        if let Err(panic) = outcome {
                            eprintln!("case {i}, seed {seed:#x}");
                            std::panic::resume_unwind(panic);
                        }
                        std::fs::remove_dir_all(&dir).unwrap();
                        done.fetch_add(1, Ordering::Relaxed);
                    }
                });
            }
        });
        assert_eq!(done.load(Ordering::Relaxed), TRIALS);
    }

    /// A command as PR7 will admit it: parameters and result both held to the spec.
    fn call(engine: &mut NativeEngine, name: &str, params: Value) -> Result<Value, CommandError> {
        let spec = SpecRegistry::find_command(name).unwrap();
        let mut files = DirectFiles;
        let mut ctx = NativeContext {
            engine,
            files: &mut files,
        };
        let result = ops::dispatch(&mut ctx, name, &params)?;
        let bad = validate_params(&params, &spec.params_schema);
        assert!(bad.is_empty(), "{name} params: {bad:?}\n{params}");
        let bad = validate_params(&result, &spec.result_schema);
        assert!(bad.is_empty(), "{name} result: {bad:?}\n{result}");
        Ok(result)
    }

    fn run(engine: &mut NativeEngine, name: &str, params: Value) -> Value {
        call(engine, name, params.clone()).unwrap_or_else(|e| panic!("{name} {params}: {e:?}"))
    }

    fn text(path: &Path) -> String {
        path.to_string_lossy().into_owned()
    }

    fn names_in(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    /// A displaced grid of quads and triangles with corner UVs, flat or smooth
    /// normals, per-face materials and a rotated, unevenly scaled transform.
    fn grid(rng: &mut Rng, name: &str, materials: usize) -> Mesh {
        let (nx, ny) = (1 + rng.below(3), 1 + rng.below(3));
        let mut mesh = Mesh::named(name);
        for y in 0..=ny {
            for x in 0..=nx {
                let z = rng.below(16) as f32 / 32.0;
                mesh.positions.push([x as f32 * 0.5, y as f32 * 0.5, z]);
            }
        }
        let at = |x: u32, y: u32| y * (nx + 1) + x;
        for y in 0..ny {
            for x in 0..nx {
                let [a, b, c, d] = [at(x, y), at(x + 1, y), at(x + 1, y + 1), at(x, y + 1)];
                let slot = rng.below(materials as u32);
                if rng.below(3) == 0 {
                    mesh.push_face(&[a, b, c]);
                    mesh.push_face(&[a, c, d]);
                    mesh.face_slots.extend([slot, slot]);
                } else {
                    mesh.push_face(&[a, b, c, d]);
                    mesh.face_slots.push(slot);
                }
            }
        }
        let smooth = rng.below(2) == 0;
        let mut vertex = vec![Vec3::ZERO; mesh.positions.len()];
        let faces: Vec<Vec3> = mesh.faces().map(|face| mesh.face_normal(face)).collect();
        for (index, face) in mesh.faces().enumerate() {
            for corner in face {
                vertex[mesh.corners[corner] as usize] += faces[index];
            }
        }
        let ranges: Vec<_> = mesh.faces().collect();
        for (index, face) in ranges.into_iter().enumerate() {
            for corner in face {
                let v = mesh.corners[corner] as usize;
                let normal = if smooth {
                    vertex[v].normalize()
                } else {
                    faces[index]
                };
                mesh.normals.push(normal.to_array());
                let p = mesh.positions[v];
                mesh.uvs
                    .push([p[0] / (nx as f32 * 0.5), p[1] / (ny as f32 * 0.5)]);
            }
        }
        mesh.slots = (0..materials).map(Some).collect();
        let pick =
            |rng: &mut Rng, span: u32| rng.below(2 * span + 1) as f32 * 0.25 - span as f32 * 0.25;
        let translation = Vec3::new(pick(rng, 8), pick(rng, 8), pick(rng, 8));
        let rotation = Quat::from_euler(
            EulerRot::ZYX,
            rng.unit() * 6.0,
            rng.unit() * 3.0 - 1.5,
            rng.unit() * 6.0,
        );
        let scale = Vec3::new(
            0.5 + rng.below(4) as f32 * 0.5,
            0.5 + rng.below(4) as f32 * 0.5,
            0.5 + rng.below(4) as f32 * 0.5,
        );
        mesh.set_matrix(Mat4::from_scale_rotation_translation(
            scale,
            rotation,
            translation,
        ));
        mesh
    }

    fn model(i: usize, rng: &mut Rng) -> Model {
        let mut model = Model::default();
        let materials = 1 + rng.below(3) as usize;
        for k in 0..materials {
            let index = model.material(&format!("Paint {i} {k}"));
            model.materials[index].base_color = [rng.unit(), rng.unit(), rng.unit(), 1.0];
            model.materials[index].roughness = rng.unit();
            model.materials[index].metallic = rng.unit();
        }
        for k in 0..2 {
            model
                .meshes
                .push(grid(rng, &format!("Grid{i}_{k}"), materials));
        }
        model
    }

    fn baked(mesh: &Mesh) -> Mesh {
        let mut mesh = mesh.clone();
        mesh.bake();
        mesh
    }

    fn close(a: [f32; 3], b: [f32; 3], tolerance: f32) -> bool {
        (Vec3::from_array(a) - Vec3::from_array(b)).length() <= tolerance
    }

    fn corner_position(mesh: &Mesh, corner: usize) -> [f32; 3] {
        mesh.positions[mesh.corners[corner] as usize]
    }

    fn material_of<'a>(model: &'a Model, mesh: &Mesh, face: usize) -> &'a str {
        let slot = mesh.slots[mesh.slot_of(face) as usize].unwrap();
        &model.materials[slot].name
    }

    /// Polygons, corner attributes and material groups, corner by corner.
    fn same_polygons(source: (&Model, &Mesh), read: (&Model, &Mesh), exact: bool, normals: bool) {
        let (a, b) = (source.1, read.1);
        let tolerance = if exact { 0.0 } else { 2e-5 };
        assert_eq!(a.face_offsets, b.face_offsets, "{}", a.name);
        assert_eq!(b.uvs.len(), b.corners.len(), "{}", a.name);
        assert!(!normals || b.normals.len() == b.corners.len(), "{}", a.name);
        for corner in 0..a.corners.len() {
            let (p, q) = (corner_position(a, corner), corner_position(b, corner));
            assert!(close(p, q, tolerance), "{}: {p:?} vs {q:?}", a.name);
            let (u, v) = (a.uvs[corner], b.uvs[corner]);
            assert!(
                (u[0] - v[0]).abs() <= 1e-6 && (u[1] - v[1]).abs() <= 1e-6,
                "{u:?} vs {v:?}"
            );
            if normals {
                assert!(
                    close(a.normals[corner], b.normals[corner], 2e-5),
                    "{}",
                    a.name
                );
            }
        }
        for face in 0..a.face_count() {
            assert_eq!(material_of(source.0, a, face), material_of(read.0, b, face));
        }
    }

    /// Triangle count, surface area and world bounds of every mesh together.
    fn signature(model: &Model) -> (usize, f64, [f32; 3], [f32; 3]) {
        let (mut area, mut low, mut high) = (0f64, [f32::MAX; 3], [f32::MIN; 3]);
        for mesh in model.meshes.iter().map(baked) {
            for face in mesh.faces() {
                let ring: Vec<Vec3> = face
                    .map(|c| Vec3::from_array(corner_position(&mesh, c)))
                    .collect();
                for k in 1..ring.len() - 1 {
                    area +=
                        f64::from((ring[k] - ring[0]).cross(ring[k + 1] - ring[0]).length()) / 2.0;
                }
            }
            for p in &mesh.positions {
                for axis in 0..3 {
                    low[axis] = low[axis].min(p[axis]);
                    high[axis] = high[axis].max(p[axis]);
                }
            }
        }
        (model.triangle_count(), area, low, high)
    }

    /// The same triangles, bounds and world points. `fanned` formats keep each
    /// polygon's fan, so their area is the same too; a GLB may pick a quad's
    /// other diagonal.
    fn same_signature(first: &Model, second: &Model, what: &str, fanned: bool) {
        let (a, b) = (signature(first), signature(second));
        assert_eq!(a.0, b.0, "{what}: triangles");
        if fanned {
            assert!(
                (a.1 - b.1).abs() <= 1e-3 * a.1.max(1.0),
                "{what}: area {} vs {}",
                a.1,
                b.1
            );
        }
        assert!(
            close(a.2, b.2, 1e-3) && close(a.3, b.3, 1e-3),
            "{what}: bounds {a:?} vs {b:?}"
        );
        let points = |model: &Model| -> Vec<[f32; 3]> {
            model
                .meshes
                .iter()
                .map(baked)
                .flat_map(|mesh| mesh.positions)
                .collect()
        };
        let (p, q) = (points(first), points(second));
        for (from, to) in [(&p, &q), (&q, &p)] {
            for point in from {
                assert!(
                    to.iter().any(|other| close(*point, *other, 1e-4)),
                    "{what}: {point:?} is missing"
                );
            }
        }
    }

    fn whole(names: &[String]) -> Selection {
        Selection {
            objects: names.to_vec(),
            selected_only: false,
            apply_modifiers: true,
        }
    }

    fn by_name<'a>(model: &'a Model, name: &str) -> &'a Mesh {
        model.meshes.iter().find(|mesh| mesh.name == name).unwrap()
    }

    #[test]
    fn p_ob_9_exchange_round_trips_and_library_loads() {
        cases(|i, rng, dir| {
            let source = model(i, rng);
            let world: Vec<Mesh> = source.meshes.iter().map(baked).collect();

            // OBJ: every polygon, corner normal, corner UV and material group.
            let written = ops::obj::write(&source, "m.mtl");
            let mtl = written.mtl.clone().unwrap();
            let read = ops::obj::read(&written.obj, "x", &|name| {
                (name == "m.mtl").then(|| mtl.clone())
            })
            .unwrap();
            assert_eq!(read.meshes.len(), world.len());
            for (a, b) in world.iter().zip(&read.meshes) {
                assert_eq!(a.name, b.name);
                same_polygons((&source, a), (&read, b), true, true);
            }
            assert_eq!(source.materials.len(), read.materials.len());
            for (a, b) in source.materials.iter().zip(&read.materials) {
                assert_eq!(
                    (a.base_color, a.roughness, a.metallic),
                    (b.base_color, b.roughness, b.metallic)
                );
            }
            // STL: the fanned triangles in order, with their own facet normals.
            let read = ops::stl::read(&ops::stl::write(&source).unwrap(), "x").unwrap();
            assert_eq!(read.triangle_count(), source.triangle_count());
            let soup = &read.meshes[0];
            let mut corner = 0;
            for mesh in &world {
                for face in mesh.faces() {
                    for k in 1..face.len() - 1 {
                        for c in [face.start, face.start + k, face.start + k + 1] {
                            assert_eq!(corner_position(soup, corner), corner_position(mesh, c));
                            corner += 1;
                        }
                    }
                }
            }
            assert_eq!(soup.normals.len(), soup.corners.len());
            for (face, normals) in soup.faces().zip(soup.normals.chunks(3)) {
                let own = soup.face_normal(face);
                assert!(normals.iter().all(|n| close(*n, own.to_array(), 1e-5)));
            }
            // FBX: the same through the vendored writer and reader.
            let file = dir.join("codec.fbx");
            ops::fbx::write(&source, &file).unwrap();
            let read = ops::fbx::read(&std::fs::read(&file).unwrap()).unwrap();
            assert_eq!(read.meshes.len(), world.len());
            for a in &world {
                same_polygons(
                    (&source, a),
                    (&read, &baked(by_name(&read, &a.name))),
                    false,
                    true,
                );
            }
            std::fs::remove_file(&file).unwrap();

            // The same scene in a document, measured by export.glb.
            let options = BuildOptions {
                merge_vertices: false,
                merge_material_slots: true,
            };
            let mut a = NativeEngine::new().unwrap();
            let names = scene::build(&mut a, &source, &options).unwrap().objects;
            assert_eq!(
                names,
                world
                    .iter()
                    .map(|mesh| mesh.name.clone())
                    .collect::<Vec<_>>()
            );
            let authored = a.exact_save().to_vec();
            let (triangles, _, low, high) = signature(&source);
            let report = run(
                &mut a,
                "export.glb",
                json!({"path": text(&dir.join("qa.glb"))}),
            );
            assert_eq!(report["triangles"], triangles);
            assert_eq!(report["objects"], world.len());
            assert_eq!(report["degenerate_tris"], 0);
            let bound = |key: &str| -> [f32; 3] {
                serde_json::from_value(report["bounds_yup"][key].clone()).unwrap()
            };
            assert!(
                close(bound("min"), [low[0], low[2], -high[1]], 1e-3),
                "{report}"
            );
            assert!(
                close(bound("max"), [high[0], high[2], -low[1]], 1e-3),
                "{report}"
            );

            // Export one format, import it into a fresh document, compare.
            let extension = ["glb", "gltf", "obj", "stl", "fbx"][i % 5];
            let file = dir.join(format!("scene.{extension}"));
            let exported = run(
                &mut a,
                "asset.export",
                json!({"path": text(&file), "objects": names}),
            );
            let mut written: Vec<String> =
                serde_json::from_value(exported["objects"].clone()).unwrap();
            written.sort();
            assert_eq!(written, names, "{extension}");
            assert_eq!(exported["bytes"], std::fs::metadata(&file).unwrap().len());
            assert_eq!(a.exact_save(), authored, "an export never edits the scene");
            let mut b = NativeEngine::new().unwrap();
            let imported = run(&mut b, "asset.import", json!({"path": text(&file)}));
            let objects: Vec<String> =
                serde_json::from_value(imported["datablocks"]["objects"].clone()).unwrap();
            if extension != "stl" {
                // A glTF scene lists its nodes in entity order.
                let (mut got, mut want) = (objects.clone(), names.clone());
                got.sort();
                want.sort();
                assert_eq!(got, want, "{extension}");
            }
            let selected: Vec<String> = b
                .selected_objects()
                .unwrap()
                .into_iter()
                .map(|h| b.value(h).unwrap().id_name().to_owned())
                .collect();
            assert_eq!(selected, objects);
            let (first, _) = scene::collect(&a, &whole(&names)).unwrap();
            let (second, _) = scene::collect(&b, &whole(&objects)).unwrap();
            same_signature(&source, &first, "authored", true);
            same_signature(
                &first,
                &second,
                extension,
                !matches!(extension, "glb" | "gltf"),
            );
            if matches!(extension, "obj" | "fbx") {
                for mesh in &first.meshes {
                    same_polygons(
                        (&first, &baked(mesh)),
                        (&second, &baked(by_name(&second, &mesh.name))),
                        false,
                        false,
                    );
                }
            }
            if matches!(extension, "obj" | "fbx") {
                // The materials faces use keep their names.
                let used = |model: &Model| {
                    let mut names = std::collections::BTreeSet::new();
                    for mesh in &model.meshes {
                        for face in 0..mesh.face_count() {
                            names.insert(material_of(model, mesh, face).to_owned());
                        }
                    }
                    names
                };
                assert_eq!(used(&first), used(&second), "{extension}");
            } else if extension != "stl" {
                // The GLB writer keeps a material's values, not its name: the
                // colours faces use are the same set on both sides.
                let colours = |model: &Model| {
                    let mut used = Vec::new();
                    for mesh in &model.meshes {
                        for face in 0..mesh.face_count() {
                            let slot = mesh.slots[mesh.slot_of(face) as usize].unwrap();
                            let [r, g, b, _] = model.materials[slot].base_color;
                            if !used.iter().any(|other| close(*other, [r, g, b], 1e-3)) {
                                used.push([r, g, b]);
                            }
                        }
                    }
                    used
                };
                let (before, after) = (colours(&first), colours(&second));
                assert_eq!(before.len(), after.len(), "{extension}");
                for colour in &before {
                    assert!(
                        after.iter().any(|other| close(*colour, *other, 1e-3)),
                        "{extension}: {colour:?} is missing"
                    );
                }
            }
            {
                // No native writer: refused by name, and an over-budget glTF keeps the old file.
                for name in ["scene.usdc", "scene.abc"] {
                    let error = call(
                        &mut a,
                        "asset.export",
                        json!({"path": text(&dir.join(name))}),
                    )
                    .unwrap_err();
                    assert_eq!(error.code, ErrorCode::InvalidState);
                    assert!(!dir.join(name).exists());
                }
                let kept = dir.join("kept.glb");
                std::fs::write(&kept, b"previous").unwrap();
                let params = json!({"path": text(&kept), "budget": {"triangles": triangles - 1}});
                assert_eq!(
                    call(&mut a, "asset.export", params).unwrap_err().code,
                    ErrorCode::ValidationError
                );
                assert_eq!(std::fs::read(&kept).unwrap(), b"previous");
                assert!(!names_in(dir).iter().any(|name| name.starts_with(".ba-")));
            }

            // The document as a library: append, link or override its first object.
            let library = dir.join("library.blend");
            a.file_save_exact(&library).unwrap();
            let root = &names[0];
            let listed = run(
                &mut a.clone_empty(),
                "asset.library",
                json!({"path": text(&library)}),
            );
            for name in &names {
                assert!(
                    listed["datablocks"]["objects"]
                        .as_array()
                        .unwrap()
                        .contains(&json!(name))
                );
            }
            let mode = i % 3;
            let mut c = NativeEngine::new().unwrap();
            let mut params = json!({"path": text(&library), "datablocks": {"objects": [root]}});
            if mode > 0 {
                params["link"] = json!(true);
            }
            if mode == 2 {
                params["override"] = json!(true);
            }
            let loaded = run(&mut c, "asset.load", params.clone());
            assert_eq!(loaded["datablocks"], json!({"objects": [root]}));
            assert_eq!(loaded["loaded_count"], 1);
            // An override shares its name with the linked original it edits.
            let shadowed = if mode == 2 {
                json!([{"type": "objects", "name": root}])
            } else {
                json!([])
            };
            assert_eq!(loaded["shadowed"], shadowed);
            let object = c.find(Kind::Object, root).unwrap();
            let original = a.find(Kind::Object, root).unwrap();
            let (theirs, ours) = (
                a.mesh_geometry(original).unwrap(),
                c.mesh_geometry(object).unwrap(),
            );
            assert_eq!(theirs, ours, "the mesh came along");
            let slot_names = |engine: &NativeEngine, object| -> Vec<String> {
                engine
                    .material_slots(object)
                    .unwrap()
                    .into_iter()
                    .map(|slot| engine.value(slot.unwrap()).unwrap().id_name().to_owned())
                    .collect()
            };
            assert_eq!(
                slot_names(&a, original),
                slot_names(&c, object),
                "and its materials"
            );
            if let Some(other) = names.get(1) {
                assert!(
                    c.find(Kind::Object, other).is_err(),
                    "an unrelated object stays behind"
                );
            }
            let local = c
                .document()
                .ids("OB")
                .filter(|v| v.id_name() == root.as_str() && v.ptr("id.lib") == 0)
                .count();
            let moved = c.set_vec(object, "location", &[1.0, 2.0, 3.0]);
            let libraries = if mode == 0 {
                json!([])
            } else {
                json!([text(&library)])
            };
            assert_eq!(loaded["libraries"], libraries);
            match mode {
                0 => {
                    assert_eq!(local, 1);
                    moved.unwrap();
                    assert_eq!(
                        loaded["not_in_scene"],
                        json!([{"type": "objects", "name": root}])
                    );
                    let mut again = params.clone();
                    again["reuse_local"] = json!(true);
                    let before = c.items(Kind::Object).len();
                    assert_eq!(
                        run(&mut c, "asset.load", again)["datablocks"],
                        json!({"objects": [root]})
                    );
                    assert_eq!(c.items(Kind::Object).len(), before);
                    let copy = run(&mut c, "asset.load", params.clone());
                    assert_eq!(
                        copy["datablocks"],
                        json!({"objects": [format!("{root}.001")]})
                    );
                }
                1 => {
                    assert_eq!(local, 0);
                    assert!(moved.is_err(), "linked data is read-only");
                }
                _ => {
                    assert_eq!(local, 1);
                    moved.unwrap();
                    assert!(
                        loaded.get("not_in_scene").is_none(),
                        "an override is in the scene"
                    );
                }
            }
            NativeEngine::from_bytes(c.exact_save()).unwrap();
            let before = c.exact_save().to_vec();
            let missing =
                json!({"path": text(&library), "datablocks": {"objects": [root, "Nope"]}});
            assert_eq!(
                call(&mut c, "asset.load", missing).unwrap_err().code,
                ErrorCode::NotFound
            );
            assert_eq!(c.exact_save(), before);

            // A catalog keeps one UUID per path, and a tagged data-block is its asset.
            let path = format!("kit{}/part{i}", rng.below(5));
            let create = json!({"path": text(&library), "create": [path]});
            let made = run(&mut c, "asset.catalog", create.clone());
            assert_eq!(made["created"], json!([path]));
            let id = made["catalogs"].as_array().unwrap().last().unwrap()["id"]
                .as_str()
                .unwrap()
                .to_owned();
            assert_eq!(
                (id.len(), &id[14..15], id.matches('-').count()),
                (36, "4", 4)
            );
            let again = run(&mut c, "asset.catalog", create);
            assert_eq!(
                (again["created"].clone(), again["catalogs"].clone()),
                (json!([]), made["catalogs"].clone())
            );
            let catalog = ba_blend::linker::catalogs(&library).unwrap().pop().unwrap();
            assert_eq!(
                (catalog.id.as_str(), catalog.path.as_str()),
                (id.as_str(), path.as_str())
            );
            let tagged = ops::library::tag_asset(
                &std::fs::read(&library).unwrap(),
                "objects",
                root,
                &catalog,
            )
            .unwrap();
            std::fs::write(&library, tagged).unwrap();
            let assets = run(
                &mut c,
                "asset.library",
                json!({"path": text(&library), "assets_only": true}),
            );
            assert_eq!(assets["datablocks"], json!({"objects": [root]}));
            assert_eq!(assets["assets"][0]["catalog_id"], json!(id));
            assert_eq!(assets["assets"][0]["catalog"], json!(path));
            let mut d = NativeEngine::new().unwrap();
            let only = json!({"path": text(&library), "datablocks": {"objects": [root]}, "assets_only": true});
            run(&mut d, "asset.load", only);
            let document = ba_blend::Blend::parse(d.exact_save()).unwrap();
            let kept = ba_blend::linker::inspect(&document, true);
            assert_eq!(kept.len(), 1);
            assert_eq!(
                (kept[0].name.as_str(), kept[0].catalog_id.as_str()),
                (root.as_str(), id.as_str())
            );
            if let Some(other) = names.get(1) {
                let only = json!({"path": text(&library), "datablocks": {"objects": [other]}, "assets_only": true});
                assert_eq!(
                    call(&mut d, "asset.load", only).unwrap_err().code,
                    ErrorCode::NotFound
                );
            }
        });
    }

    trait Fresh {
        fn clone_empty(&self) -> NativeEngine;
    }
    impl Fresh for NativeEngine {
        /// Listing a library needs a document, not this one's contents.
        fn clone_empty(&self) -> NativeEngine {
            NativeEngine::new().unwrap()
        }
    }

    /// A PNG with an EXIF orientation chunk spliced in after IHDR.
    fn png_with_exif(image: &image::RgbaImage, orientation: u8, prefixed: bool) -> Vec<u8> {
        let mut tiff = Vec::new();
        if prefixed {
            tiff.extend_from_slice(b"Exif\0\0");
        }
        tiff.extend_from_slice(b"II\x2a\x00");
        tiff.extend_from_slice(&8u32.to_le_bytes());
        tiff.extend_from_slice(&1u16.to_le_bytes());
        tiff.extend_from_slice(&0x0112u16.to_le_bytes());
        tiff.extend_from_slice(&3u16.to_le_bytes());
        tiff.extend_from_slice(&1u32.to_le_bytes());
        tiff.extend_from_slice(&u16::from(orientation).to_le_bytes());
        tiff.extend_from_slice(&[0; 6]);
        let mut plain = Vec::new();
        image
            .write_to(
                &mut std::io::Cursor::new(&mut plain),
                image::ImageFormat::Png,
            )
            .unwrap();
        let mut out = plain[..33].to_vec();
        out.extend_from_slice(&(tiff.len() as u32).to_be_bytes());
        let start = out.len();
        out.extend_from_slice(b"eXIf");
        out.extend_from_slice(&tiff);
        let mut crc = 0xffff_ffffu32;
        for &byte in &out[start..] {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                crc = if crc & 1 != 0 {
                    (crc >> 1) ^ 0xedb8_8320
                } else {
                    crc >> 1
                };
            }
        }
        out.extend_from_slice(&(!crc).to_be_bytes());
        out.extend_from_slice(&plain[33..]);
        out
    }

    fn rgba8(path: &Path) -> image::RgbaImage {
        image::open(path).unwrap().into_rgba8()
    }

    fn near(a: &[u8], b: &[u8], tolerance: i32) -> bool {
        a.iter()
            .zip(b)
            .all(|(a, b)| (i32::from(*a) - i32::from(*b)).abs() <= tolerance)
    }

    fn image_properties(i: usize, rng: &mut Rng, dir: &Path) {
        let (width, height) = (2 + rng.below(11), 2 + rng.below(9));
        let hdr = i % 2 == 1;
        let mut rgba = Vec::new();
        for _ in 0..width * height {
            for channel in 0..4 {
                rgba.push(match (channel, hdr, rng.below(6)) {
                    (3, _, _) => rng.below(1 << 16) as f32 / 65535.0,
                    (_, true, 0) => rng.unit() * 8.0,
                    (_, true, 1) => -rng.unit(),
                    (_, _, 2) => 1.0,
                    (_, _, 3) => 0.0,
                    _ => rng.below(1 << 16) as f32 / 65535.0,
                });
            }
        }
        let pixels = ImagePixels::new(width, height, rgba).unwrap();
        // The image is stored as a 16-bit PNG, or as a float EXR that keeps HDR.
        let packed = if hdr {
            ops::image::encode_exr(&pixels, 32).unwrap()
        } else {
            let samples: Vec<u16> = pixels
                .rgba
                .chunks(width as usize * 4)
                .rev()
                .flatten()
                .map(|v| (v * 65535.0).round() as u16)
                .collect();
            let buffer =
                image::ImageBuffer::<image::Rgba<u16>, _>::from_raw(width, height, samples)
                    .unwrap();
            let mut out = Vec::new();
            image::DynamicImage::ImageRgba16(buffer)
                .write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png)
                .unwrap();
            out
        };
        let mut engine = NativeEngine::new().unwrap();
        let scene = engine.active_scene().unwrap();
        engine
            .set_json(scene, "view_settings.view_transform", json!("Standard"))
            .unwrap();
        let handle = engine.create_packed_image("Map", "", &packed).unwrap();
        let stored = engine.image_pixels(handle).unwrap();
        assert_eq!(stored, pixels, "the stored pixels are the source's");
        let before = engine.exact_save().to_vec();
        let row = |y: u32| {
            let start = ((height - 1 - y) * width * 4) as usize;
            &stored.rgba[start..start + width as usize * 4]
        };
        let save = |engine: &mut NativeEngine, file: &str, depth: Option<u32>| -> PathBuf {
            let path = dir.join(file);
            let mut params = json!({"image": "Map", "path": text(&path), "raw": true});
            if let Some(depth) = depth {
                params["bit_depth"] = json!(depth);
            }
            let saved = run(engine, "image.save", params);
            assert_eq!(saved["bytes"], std::fs::metadata(&path).unwrap().len());
            assert_eq!(
                saved["format"],
                if file.ends_with("png") {
                    "PNG"
                } else {
                    "OPEN_EXR"
                }
            );
            path
        };
        // PNG clamps and rounds to nearest, top row first.
        let a = save(&mut engine, "a_0001.png", None);
        let eight = match image::open(&a).unwrap() {
            image::DynamicImage::ImageRgba8(image) => image,
            other => panic!("expected 8-bit RGBA, got {:?}", other.color()),
        };
        for y in 0..height {
            for (x, v) in row(y).iter().enumerate() {
                let want = (f64::from(v.clamp(0.0, 1.0)) * 255.0).round() as u8;
                assert_eq!(eight.as_raw()[(y * width * 4) as usize + x], want);
            }
        }
        let sixteen = match image::open(save(&mut engine, "deep.png", Some(16))).unwrap() {
            image::DynamicImage::ImageRgba16(image) => image,
            other => panic!("expected 16-bit RGBA, got {:?}", other.color()),
        };
        for y in 0..height {
            for (x, v) in row(y).iter().enumerate() {
                let want = (f64::from(v.clamp(0.0, 1.0)) * 65535.0).round() as u16;
                assert_eq!(sixteen.as_raw()[(y * width * 4) as usize + x], want);
            }
        }
        // EXR keeps every value: exactly as float, to the nearest half otherwise.
        let float =
            decode_image_pixels(&std::fs::read(save(&mut engine, "float.exr", None)).unwrap())
                .unwrap();
        assert_eq!(float, stored);
        let half =
            decode_image_pixels(&std::fs::read(save(&mut engine, "half.exr", Some(16))).unwrap())
                .unwrap();
        for (a, b) in half.rgba.iter().zip(&stored.rgba) {
            assert_eq!(*a, exr::prelude::f16::from_f32(*b).to_f32());
        }
        // A colour-managed save through the Standard view: display-referred
        // pixels are the raw ones, scene-linear ones take the sRGB transfer.
        let managed = dir.join("managed.png");
        run(
            &mut engine,
            "image.save",
            json!({"image": "Map", "path": text(&managed)}),
        );
        let shown = rgba8(&managed);
        if hdr {
            for y in 0..height {
                let values = row(y);
                for (x, v) in values.iter().enumerate() {
                    // A float buffer's colour is associated: the view sees it
                    // divided by a partial alpha.
                    let alpha = values[x / 4 * 4 + 3];
                    let v = if x % 4 != 3 && alpha != 0.0 && alpha != 1.0 {
                        v / alpha
                    } else {
                        *v
                    };
                    let v = v.clamp(0.0, 1.0);
                    let encoded = if x % 4 == 3 {
                        v
                    } else if v <= 0.003_130_8 {
                        12.92 * v
                    } else {
                        1.055 * v.powf(1.0 / 2.4) - 0.055
                    };
                    let got = shown.as_raw()[(y * width * 4) as usize + x];
                    assert!(
                        (f32::from(got) - encoded * 255.0).abs() <= 1.0,
                        "{got} vs {encoded}"
                    );
                }
            }
        } else {
            assert_eq!(shown, eight);
        }
        std::fs::remove_file(managed).unwrap();
        let refused = json!({"image": "Map", "path": text(&dir.join("no.png")), "raw": true, "bit_depth": 32});
        assert_eq!(
            call(&mut engine, "image.save", refused).unwrap_err().code,
            ErrorCode::ValidationError
        );
        assert_eq!(engine.exact_save(), before, "a save never edits the image");
        // A view this writer cannot apply is refused, not skipped.
        engine
            .set_json(
                scene,
                "view_settings.view_transform",
                json!("Khronos PBR Neutral"),
            )
            .unwrap();
        let refused = json!({"image": "Map", "path": text(&dir.join("no.png"))});
        assert_eq!(
            call(&mut engine, "image.save", refused).unwrap_err().code,
            ErrorCode::InvalidState
        );

        // Measurements of the 8-bit file against the same bytes.
        let reds: Vec<u8> = eight.pixels().map(|p| p[0]).collect();
        let cut = reds[rng.below(reds.len() as u32) as usize];
        let stats = run(
            &mut engine,
            "image.stats",
            json!({"path": text(&a), "mask": format!("r>{cut}")}),
        );
        assert_eq!(
            (stats["width"].clone(), stats["height"].clone()),
            (json!(width), json!(height))
        );
        assert_eq!(stats["box"], json!([0, 0, width - 1, height - 1]));
        assert_eq!(stats["r"]["min"], json!(reds.iter().min().unwrap()));
        assert_eq!(stats["r"]["max"], json!(reds.iter().max().unwrap()));
        let mean = reds.iter().map(|v| f64::from(*v)).sum::<f64>() / reds.len() as f64;
        assert!((stats["r"]["mean"].as_f64().unwrap() - mean).abs() < 1e-6);
        assert_eq!(
            stats["mask"]["pixels"],
            reds.iter().filter(|v| **v > cut).count()
        );
        let (x, y) = (rng.below(width), rng.below(height));
        let one = run(
            &mut engine,
            "image.stats",
            json!({"path": text(&a), "box": [x, y, x, y]}),
        );
        assert_eq!(one["r"]["max"], json!(eight.get_pixel(x, y)[0]));

        // One changed pixel is one changed pixel, at its place.
        let mut changed = stored.clone();
        let at = (((height - 1 - y) * width + x) * 4) as usize;
        changed.rgba[at] = if changed.rgba[at].clamp(0.0, 1.0) < 0.5 {
            1.0
        } else {
            0.0
        };
        engine
            .set_image_pixels_as(handle, &changed, if hdr { "OPEN_EXR" } else { "PNG" })
            .unwrap();
        std::fs::copy(&a, dir.join("a_0002.png")).unwrap();
        let b = save(&mut engine, "a_0003.png", None);
        let same = run(
            &mut engine,
            "image.diff",
            json!({"a": text(&a), "b": text(&dir.join("a_0002.png"))}),
        );
        assert_eq!(
            (
                same["identical"].clone(),
                same["mae"].clone(),
                same["psnr_db"].clone()
            ),
            (json!(true), json!(0.0), Value::Null)
        );
        let diff = run(
            &mut engine,
            "image.diff",
            json!({"a": text(&a), "b": text(&b), "threshold": 64}),
        );
        assert_eq!(diff["identical"], false);
        assert_eq!(diff["changed_pixels"].as_f64(), Some(1.0));
        assert_eq!(diff["changed_bbox"], json!([x, y, x, y]));
        assert!(diff["max_abs_diff"].as_f64().unwrap() >= 127.0);
        let series = run(
            &mut engine,
            "image.diff",
            json!({"sequence": text(&dir.join("a_*.png"))}),
        );
        let rows = series["results"].as_array().unwrap();
        assert_eq!(
            rows.iter()
                .map(|row| row["identical"].clone())
                .collect::<Vec<_>>(),
            [json!(true), json!(false)]
        );
        assert_eq!(
            names_in(dir),
            [
                "a_0001.png",
                "a_0002.png",
                "a_0003.png",
                "deep.png",
                "float.exr",
                "half.exr"
            ],
            "every save replaced its file and left nothing else"
        );
    }

    fn texture_properties(i: usize, rng: &mut Rng, dir: &Path) {
        let mut engine = NativeEngine::new().unwrap();
        let color = |rng: &mut Rng| {
            image::Rgba([
                40 + rng.below(200) as u8,
                40 + rng.below(200) as u8,
                40 + rng.below(200) as u8,
                255,
            ])
        };
        // Four flat quadrants photographed in every EXIF orientation.
        let (w, h) = (2 * (8 + rng.below(8)), 2 * (6 + rng.below(8)));
        let quadrants = [color(rng), color(rng), color(rng), color(rng)];
        let photo = image::RgbaImage::from_fn(w, h, |x, y| {
            quadrants[(2 * (y / (h / 2)) + x / (w / 2)) as usize]
        });
        let orientation = 1 + (i % 8) as u8;
        let file = dir.join("photo.png");
        std::fs::write(&file, png_with_exif(&photo, orientation, (i / 8) % 2 == 1)).unwrap();
        let mut upright = image::DynamicImage::ImageRgba8(photo);
        upright.apply_orientation(image::metadata::Orientation::from_exif(orientation).unwrap());
        let upright = upright.into_rgba8();
        let (uw, uh) = upright.dimensions();
        assert_eq!((uw, uh), if orientation >= 5 { (h, w) } else { (w, h) });
        let (qx, qy) = (rng.below(2) * (uw / 2), rng.below(2) * (uh / 2));
        let expected = *upright.get_pixel(qx + 2, qy + 2);
        let (sw, sh) = (8 + rng.below(12), 20 + rng.below(12));
        let (tile, pbr) = (i.is_multiple_of(2), i.is_multiple_of(4));
        let out = dir.join("tile");
        let extracted = run(
            &mut engine,
            "texture.extract",
            json!({"image": text(&file), "out": text(&out), "size": [sw, sh], "tileable": tile, "pbr": pbr,
                "box": [qx + 1, qy + 1, qx + uw / 2 - 2, qy + uh / 2 - 2], "meters_per_px": 0.01}),
        );
        assert_eq!(extracted["exif_orientation"], orientation);
        assert_eq!(extracted["source_size"], json!([uw, uh]));
        assert_eq!(
            extracted["size"],
            json!([sw, sh]),
            "a non-square size is kept"
        );
        let maps: &[&str] = if pbr {
            &[
                "albedo.png",
                "normal.png",
                "height.png",
                "roughness.png",
                "cavity.png",
            ]
        } else {
            &["albedo.png"]
        };
        assert_eq!(extracted["maps"], json!(maps));
        let mut written = names_in(&out);
        written.sort();
        let mut wanted: Vec<String> = maps.iter().map(|name| name.to_string()).collect();
        wanted.sort();
        assert_eq!(written, wanted);
        for map in maps {
            assert_eq!(image::image_dimensions(out.join(map)).unwrap(), (sw, sh));
        }
        let albedo = rgba8(&out.join("albedo.png"));
        assert!(
            albedo.pixels().all(|p| near(&p.0, &expected.0, 1)),
            "{orientation}: {:?} vs {expected:?}",
            albedo.get_pixel(0, 0)
        );
        let mean: [f64; 3] = serde_json::from_value(extracted["mean_srgb"].clone()).unwrap();
        for (mean, channel) in mean.iter().zip(expected.0) {
            assert!((mean * 255.0 - f64::from(channel)).abs() <= 1.0);
        }
        assert_eq!(extracted.get("seam_mae").is_some(), tile);
        if tile {
            assert!(
                extracted["seam_mae"].as_f64().unwrap() <= 1.0 / 255.0,
                "a flat tile has no seam"
            );
        }
        let size: [f64; 2] = serde_json::from_value(extracted["tile_size_m"].clone()).unwrap();
        assert!(size.iter().all(|v| v.is_finite() && *v > 0.0));
        // The pack is whole or absent: a refused request adds nothing.
        let none = dir.join("none");
        let both = json!({"image": text(&file), "out": text(&none), "box": [0, 0, 4, 4], "quad": [0, 0, 4, 0, 4, 4, 0, 4]});
        assert_eq!(
            call(&mut engine, "texture.extract", both).unwrap_err().code,
            ErrorCode::ValidationError
        );
        assert!(!none.exists());

        // Delighting: a lit flat wall flattens, and a transparent hole leaves no halo.
        let base = color(rng);
        let (lw, lh) = (48u32, 32u32);
        let lit = image::RgbaImage::from_fn(lw, lh, |x, y| {
            let hole = (20..28).contains(&x) && (12..20).contains(&y);
            let gain = 0.55 + 0.45 * x as f32 / (lw - 1) as f32;
            let c = base.0.map(|v| (f32::from(v) * gain) as u8);
            if hole {
                image::Rgba([255, 0, 255, 0])
            } else {
                image::Rgba([c[0], c[1], c[2], 255])
            }
        });
        let lit_file = dir.join("lit.png");
        lit.save(&lit_file).unwrap();
        let flat = dir.join("flat");
        let delit = run(
            &mut engine,
            "texture.delight",
            json!({"image": text(&lit_file), "out": text(&flat)}),
        );
        assert_eq!(
            (delit["size"].clone(), delit["maps"].clone()),
            (json!([lw, lh]), json!(["albedo.png"]))
        );
        let result = rgba8(&flat.join("albedo.png"));
        let spread = |image: &image::RgbaImage| {
            let luma: Vec<i32> = image
                .pixels()
                .filter(|p| p[3] > 0)
                .map(|p| i32::from(p[0]) + i32::from(p[1]) + i32::from(p[2]))
                .collect();
            luma.iter().max().unwrap() - luma.iter().min().unwrap()
        };
        assert!(
            spread(&result) * 2 < spread(&lit),
            "{} vs {}",
            spread(&result),
            spread(&lit)
        );
        for (x, y, p) in result.enumerate_pixels() {
            assert_eq!(p[3], lit.get_pixel(x, y)[3], "alpha is kept");
        }
        // The light varies along x only, so every pixel bordering the hole
        // must match the one far above it in its own column.
        let border = (19..29)
            .flat_map(|x| [(x, 11), (x, 20)])
            .chain((12..20).flat_map(|y| [(19, y), (28, y)]));
        for (x, y) in border {
            let (edge, far) = (result.get_pixel(x, y), result.get_pixel(x, 2));
            assert!(near(&edge.0, &far.0, 6), "({x}, {y}): {edge:?} vs {far:?}");
        }
        // A pack is replaced where it stands.
        std::fs::write(flat.join("albedo.png"), b"stale").unwrap();
        let again = run(
            &mut engine,
            "texture.delight",
            json!({"image": text(&lit_file), "out": text(&flat), "pbr": true}),
        );
        assert_eq!(again["files"][0], delit["files"][0]);
        assert_eq!(rgba8(&flat.join("albedo.png")), result);
        assert_eq!(
            names_in(&flat),
            [
                "albedo.png",
                "cavity.png",
                "height.png",
                "normal.png",
                "roughness.png"
            ]
        );

        // Projection: one camera above a quad, with half the UV square masked on odd trials.
        let view = color(rng);
        image::RgbaImage::from_pixel(16, 16, view)
            .save(dir.join("view.png"))
            .unwrap();
        let mesh = dir.join("quad.obj");
        std::fs::write(&mesh, "v -1 -1 0\nv 1 -1 0\nv 1 1 0\nv -1 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nf 1/1 2/2 3/3 4/4\n").unwrap();
        let views = dir.join("views.json");
        std::fs::write(&views, json!([{"image": "view.png", "eye": [0, 0, 4], "target": [0, 0, 0], "up": [0, 1, 0], "ortho_width": 4}]).to_string()).unwrap();
        let baked = dir.join("bake");
        let mut params = json!({"mesh": text(&mesh), "views": text(&views), "out": text(&baked), "size": 512, "gutter": 4});
        let masked = i % 2 == 1;
        if masked {
            let mask = image::GrayImage::from_fn(512, 512, |x, _| {
                image::Luma([if x < 256 { 255 } else { 0 }])
            });
            mask.save(dir.join("mask.png")).unwrap();
            params["mask"] = json!(text(&dir.join("mask.png")));
        }
        let projected = run(&mut engine, "texture.project", params);
        assert_eq!(projected["maps"], json!(["albedo.png", "coverage.png"]));
        assert_eq!(projected["size"], json!([512, 512]));
        assert!(
            projected["coverage_pct"].as_f64().unwrap() > 99.0,
            "{projected}"
        );
        let albedo = rgba8(&baked.join("albedo.png"));
        let coverage = image::open(baked.join("coverage.png"))
            .unwrap()
            .into_luma8();
        let inside = albedo.get_pixel(100, 256);
        assert!(near(&inside.0, &view.0, 2), "{inside:?} vs {view:?}");
        assert!(coverage.get_pixel(100, 256)[0] > 0);
        let outside = albedo.get_pixel(400, 256);
        if masked {
            assert_eq!(
                (outside[3], coverage.get_pixel(400, 256)[0]),
                (0, 0),
                "outside the mask nothing is baked"
            );
        } else {
            assert!(near(&outside.0, &view.0, 2));
        }
    }

    #[test]
    fn p_ob_10_image_saves_measurements_and_texture_tools() {
        cases(|i, rng, dir| {
            let images = dir.join("images");
            std::fs::create_dir(&images).unwrap();
            image_properties(i, rng, &images);
            let textures = dir.join("textures");
            std::fs::create_dir(&textures).unwrap();
            texture_properties(i, rng, &textures);
        });
    }
}
