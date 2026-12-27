//! Unit tests of the native asset, image and texture commands.
use super::{
    files::{DirectFiles, FileHost, Output},
    model::{Material, Mesh, Model},
    *,
};
use ba_core::dom::{Handle, Kind, NativeEngine, ResetSpec, media::ImagePixels};
use ba_protocol::CommandError;
use ba_spec::{SpecRegistry, validate_params};
use serde_json::{Value, json};
use std::path::Path;

fn factory() -> NativeEngine {
    let bytes = ResetSpec {
        factory: true,
        ..Default::default()
    }
    .encode()
    .unwrap();
    NativeEngine::from_bytes(&bytes).unwrap()
}

/// Run a command and hold its result to the spec's result schema.
fn run(engine: &mut NativeEngine, name: &str, params: Value) -> Result<Value, CommandError> {
    let spec = SpecRegistry::find_command(name).unwrap_or_else(|| panic!("no spec for {name}"));
    let mut files = DirectFiles;
    let mut ctx = NativeContext {
        engine,
        files: &mut files,
    };
    let result = dispatch(&mut ctx, name, &params)?;
    let problems = validate_params(&result, &spec.result_schema);
    assert!(problems.is_empty(), "{name}: {problems:?}\n{result}");
    Ok(result)
}

fn text(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

/// A unit quad of two materials with corner normals and UVs.
fn quad() -> Model {
    let mut model = Model::default();
    let (red, blue) = (model.material("Red"), model.material("Blue paint"));
    model.materials[red].base_color = [1.0, 0.0, 0.0, 1.0];
    model.materials[blue].roughness = 0.25;
    let mut mesh = Mesh::named("Quad");
    mesh.positions = vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.5]];
    mesh.push_face(&[0, 1, 2]);
    mesh.push_face(&[0, 2, 3]);
    mesh.normals = vec![[0., 0., 1.]; 6];
    mesh.uvs = vec![[0., 0.], [1., 0.], [1., 1.], [0., 0.], [1., 1.], [0., 1.]];
    mesh.face_slots = vec![0, 1];
    mesh.slots = vec![Some(red), Some(blue)];
    model.meshes.push(mesh);
    model
}

#[test]
fn every_handler_has_a_spec_and_the_module_is_engine_free() {
    for (name, _) in HANDLERS {
        assert!(SpecRegistry::find_command(name).is_some(), "{name}");
        assert!(handler(name).is_some());
    }
    assert!(handler("render.frame").is_none());
    let forbidden = concat!("blender", "_sys");
    for source in [
        include_str!("mod.rs"),
        include_str!("animation.rs"),
        include_str!("draco.rs"),
        include_str!("export.rs"),
        include_str!("fbx.rs"),
        include_str!("files.rs"),
        include_str!("gltf.rs"),
        include_str!("image.rs"),
        include_str!("import.rs"),
        include_str!("ktx2.rs"),
        include_str!("library.rs"),
        include_str!("meshopt.rs"),
        include_str!("model.rs"),
        include_str!("obj.rs"),
        include_str!("scene.rs"),
        include_str!("stl.rs"),
        include_str!("texture.rs"),
        include_str!("tests.rs"),
    ] {
        assert!(!source.contains(forbidden));
    }
}

#[test]
fn export_glb_measures_the_factory_cube() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("out/cube.glb");
    let mut engine = factory();
    let before = engine.exact_save().to_vec();
    let report = run(&mut engine, "export.glb", json!({"path": text(&path)})).unwrap();
    assert_eq!(report["triangles"], 12);
    assert_eq!(report["objects"], 1);
    assert_eq!(report["degenerate_tris"], 0);
    assert_eq!(report["non_manifold_edges"], 0);
    assert_eq!(report["bounds_yup"]["size"], json!([2.0, 2.0, 2.0]));
    assert_eq!(report["bytes"], std::fs::metadata(&path).unwrap().len());
    assert_eq!(
        engine.exact_save(),
        before,
        "an export does not edit the scene"
    );
    // A destination that is not .glb, and a selection without triangles, write nothing.
    let other = dir.path().join("cube.gltf");
    let refused = run(&mut engine, "export.glb", json!({"path": text(&other)})).unwrap_err();
    assert_eq!(refused.code, ErrorCode::ValidationError);
    let empty = dir.path().join("camera.glb");
    let params = json!({"path": text(&empty), "objects": ["Camera"]});
    assert!(run(&mut engine, "export.glb", params).is_err());
    assert!(!other.exists() && !empty.exists());
    let missing = json!({"path": text(&empty), "objects": ["Nope"]});
    let error = run(&mut engine, "export.glb", missing).unwrap_err();
    assert_eq!(error.code, ErrorCode::NotFound);
    let leftovers: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    assert_eq!(leftovers, ["out"], "no staging file survives");
}

#[test]
fn every_format_round_trips_the_cube() {
    let dir = tempfile::tempdir().unwrap();
    for extension in ["glb", "gltf", "obj", "stl", "fbx"] {
        // An STL has no object names: its mesh is named after the file.
        let path = dir.path().join(format!("Cube.{extension}"));
        let mut engine = factory();
        let exported = run(&mut engine, "asset.export", json!({"path": text(&path)})).unwrap();
        assert_eq!(exported["format"], extension);
        // glTF and FBX carry the scene's camera and light; OBJ and STL do not.
        let written = match extension {
            "glb" | "gltf" => json!(["Light", "Cube", "Camera"]),
            "fbx" => json!(["Cube", "Camera", "Light"]),
            _ => json!(["Cube"]),
        };
        assert_eq!(exported["objects"], written, "{extension}");
        assert_eq!(exported["bytes"], std::fs::metadata(&path).unwrap().len());
        if let Some(receipt) = exported.get("gltf") {
            assert_eq!(receipt["triangles"], 12);
            assert_eq!(receipt["unique_triangles"], 12);
            let sidecar = dir.path().join("Cube.bin");
            let extra = if extension == "gltf" {
                std::fs::metadata(sidecar).unwrap().len()
            } else {
                0
            };
            assert_eq!(
                receipt["total_bytes"].as_u64().unwrap(),
                exported["bytes"].as_u64().unwrap() + extra
            );
        }
        let mut target = NativeEngine::new().unwrap();
        let imported = run(&mut target, "asset.import", json!({"path": text(&path)})).unwrap();
        // glTF and FBX carry the scene's camera and light as well.
        let optics = matches!(extension, "glb" | "gltf" | "fbx");
        let expected = if optics {
            json!(["Cube", "Camera", "Light"])
        } else {
            json!(["Cube"])
        };
        assert_eq!(imported["datablocks"]["objects"], expected, "{extension}");
        let object = target.find(Kind::Object, "Cube").unwrap();
        let selected = target.selected_objects().unwrap();
        assert_eq!(selected.len(), if optics { 3 } else { 1 }, "{extension}");
        assert!(selected.contains(&object), "{extension}");
        let geometry = target.mesh_geometry(object).unwrap();
        let triangles: usize = geometry
            .face_offsets
            .windows(2)
            .map(|pair| (pair[1] - pair[0]) as usize - 2)
            .sum();
        assert_eq!(triangles, 12, "{extension}");
        let (mut low, mut high) = ([f32::MAX; 3], [f32::MIN; 3]);
        for p in &geometry.positions {
            for axis in 0..3 {
                low[axis] = low[axis].min(p[axis]);
                high[axis] = high[axis].max(p[axis]);
            }
        }
        assert_eq!((low, high), ([-1.0; 3], [1.0; 3]), "{extension}");
        // The copy exports to the same measurements.
        let again = dir.path().join(format!("again-{extension}.glb"));
        let report = run(&mut target, "export.glb", json!({"path": text(&again)})).unwrap();
        assert_eq!(report["triangles"], 12, "{extension}");
        assert_eq!(report["non_manifold_edges"], 0, "{extension}");
    }
}

#[test]
fn unsupported_requests_fail_closed_and_write_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let mut engine = factory();
    for (file, extra) in [
        ("a.usdc", json!({})),
        ("a.usdz", json!({})),
        ("a.abc", json!({})),
    ] {
        let path = dir.path().join(file);
        let mut params = extra;
        params["path"] = json!(text(&path));
        let error = run(&mut engine, "asset.export", params).unwrap_err();
        assert_eq!(
            error.code,
            ErrorCode::InvalidState,
            "{file}: {}",
            error.message
        );
        assert!(error.fix_hint.is_some(), "{file}");
        assert!(!path.exists(), "{file}");
    }
    for (file, extra, needle) in [
        ("a.txt", json!({}), "Cannot tell the export format"),
        ("a.glb", json!({"format": "FBX"}), "path ends in .glb"),
        ("a.stl", json!({"export_animations": true}), "no animation"),
        (
            "a.obj",
            json!({"gltf_compression": "draco"}),
            "needs a glTF file",
        ),
        (
            "a.obj",
            json!({"budget": {"triangles": 1}}),
            "need a glTF export",
        ),
        (
            "a.glb",
            json!({"objects": ["Cube"], "selected_only": true}),
            "not both",
        ),
        ("a.glb", json!({"budget": {"triangles": 11}}), "over budget"),
    ] {
        let path = dir.path().join(file);
        let mut params = extra;
        params["path"] = json!(text(&path));
        let error = run(&mut engine, "asset.export", params).unwrap_err();
        assert_eq!(error.code, ErrorCode::ValidationError, "{file}");
        assert!(error.message.contains(needle), "{}", error.message);
        assert!(!path.exists(), "{file}");
    }
    for file in ["a.usdc", "a.usdz", "a.abc"] {
        let path = dir.path().join(file);
        std::fs::write(&path, b"x").unwrap();
        let before = engine.exact_save().to_vec();
        let error = run(&mut engine, "asset.import", json!({"path": text(&path)})).unwrap_err();
        assert_eq!(error.code, ErrorCode::InvalidState, "{file}");
        assert_eq!(engine.exact_save(), before);
    }
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 3);
}

#[test]
fn obj_keeps_polygons_normals_uvs_and_material_groups() {
    let mut model = quad();
    model.meshes[0].corners = vec![0, 1, 2, 3];
    model.meshes[0].face_offsets = vec![0, 4];
    model.meshes[0].normals.truncate(4);
    model.meshes[0].uvs.truncate(4);
    model.meshes[0].face_slots = vec![1];
    let written = obj::write(&model, "quad.mtl");
    let mtl = written.mtl.clone().unwrap();
    let text = String::from_utf8(written.obj.clone()).unwrap();
    assert!(
        text.contains("usemtl Blue paint\nf 1/1/1 2/2/2 3/3/3 4/4/4\n"),
        "{text}"
    );
    let read = obj::read(&written.obj, "x", &|name| {
        (name == "quad.mtl").then(|| mtl.clone())
    })
    .unwrap();
    let mesh = &read.meshes[0];
    assert_eq!(mesh.name, "Quad");
    assert_eq!(mesh.positions, model.meshes[0].positions);
    assert_eq!(mesh.face_offsets, [0, 4]);
    assert_eq!(mesh.uvs, model.meshes[0].uvs);
    assert_eq!(mesh.normals, model.meshes[0].normals);
    let slot = mesh.slots[mesh.slot_of(0) as usize].unwrap();
    assert_eq!(read.materials[slot].name, "Blue paint");
    assert_eq!(read.materials[slot].roughness, 0.25);
    let red = read.materials.iter().find(|m| m.name == "Red").unwrap();
    assert_eq!(red.base_color, [1., 0., 0., 1.]);
    // Relative indices, a missing library, and faces without attributes.
    let loose = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nmtllib gone.mtl\nf -3 -2 -1\nl 1 2\n";
    let read = obj::read(loose, "Tri", &|_| None).unwrap();
    assert_eq!(read.meshes[0].name, "Tri");
    assert!(read.meshes[0].normals.is_empty() && read.meshes[0].uvs.is_empty());
    assert_eq!(read.warnings.len(), 2);
    assert!(obj::read(b"v 0 0 0\nf 1 2 3\n", "x", &|_| None).is_err());
    assert!(obj::read(b"v 0 0 nan\n", "x", &|_| None).is_err());
    assert!(obj::read(b"v 0 0 0\nv 1 0 0\nf 1 2 1\n", "x", &|_| None).is_err());
    // Groups belong to their object; names cannot open a comment or a continuation.
    let grouped = b"o Hero\nv 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\ng Body\nf 1 2 3\ng Head\nf 2 4 3\n";
    let read = obj::read(grouped, "x", &|_| None).unwrap();
    assert_eq!(
        (read.meshes.len(), read.meshes[0].name.as_str()),
        (1, "Hero")
    );
    assert_eq!(read.meshes[0].face_count(), 2);
    let mut odd = quad();
    odd.meshes[0].name = "Wall\\".into();
    odd.materials[0].name = "Paint #2".into();
    odd.materials[1].name = "None".into();
    let written = obj::write(&odd, "odd.mtl");
    let mtl = written.mtl.clone().unwrap();
    let read = obj::read(&written.obj, "x", &|_| Some(mtl.clone())).unwrap();
    assert_eq!(read.meshes[0].name, "Wall_");
    assert_eq!(read.meshes[0].positions.len(), 4);
    let names: Vec<&str> = read.materials.iter().map(|m| m.name.as_str()).collect();
    assert_eq!(names, ["Paint _2", "None_"]);
    assert!(read.meshes[0].slots.iter().all(Option::is_some));
    // A texture name may hold spaces and follow options.
    let mtl = b"newmtl A\nmap_Kd -s 1 1 1 -clamp on my tex.png\n";
    let mut png = Vec::new();
    ::image::RgbaImage::new(1, 1)
        .write_to(
            &mut std::io::Cursor::new(&mut png),
            ::image::ImageFormat::Png,
        )
        .unwrap();
    let load = |name: &str| match name {
        "a.mtl" => Some(mtl.to_vec()),
        "my tex.png" => Some(png.clone()),
        _ => None,
    };
    let read = obj::read(
        b"mtllib a.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl A\nf 1 2 3\n",
        "x",
        &load,
    )
    .unwrap();
    assert_eq!(read.textures[0].name, "my tex.png");
    assert_eq!(read.materials[0].texture, Some(0));
}

#[test]
fn stl_reads_binary_and_ascii_and_keeps_facet_normals() {
    let model = quad();
    let bytes = stl::write(&model).unwrap();
    assert_eq!(bytes.len(), 84 + 2 * 50);
    let read = stl::read(&bytes, "Quad").unwrap();
    let mesh = &read.meshes[0];
    assert_eq!(mesh.positions.len(), 4, "shared corners are welded");
    assert_eq!(mesh.triangle_count(), 2);
    // Blender 5.3 wm.stl_import defaults to use_facet_normal = false.
    assert!(mesh.normals.is_empty());
    let ascii = "solid one\nfacet normal 1 0 0\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid one\n";
    let read = stl::read(ascii.as_bytes(), "x").unwrap();
    assert_eq!(read.meshes[0].name, "one");
    assert!(read.meshes[0].normals.is_empty());
    assert!(stl::read(b"solid empty\nendsolid\n", "x").is_err());
    assert!(stl::read(&bytes[..120], "x").is_err());
    // Keywords in capitals, a long normal, and an unnamed solid after a named one.
    let shouted = ascii
        .to_uppercase()
        .replace("NORMAL 0 0 1", "NORMAL 0 0 1e20")
        + "solid\nendsolid\n";
    let read = stl::read(shouted.as_bytes(), "file").unwrap();
    assert_eq!(read.meshes[0].name, "ONE");
    assert!(read.meshes[0].normals.is_empty());
}

#[test]
fn fbx_keeps_polygons_normals_uvs_and_materials() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("quad.fbx");
    let model = quad();
    let bytes = fbx::write(&model, &path).unwrap();
    assert_eq!(bytes, std::fs::metadata(&path).unwrap().len());
    let mut read = fbx::read(&std::fs::read(&path).unwrap()).unwrap();
    assert_eq!(read.meshes.len(), 1);
    let mesh = &mut read.meshes[0];
    mesh.bake();
    assert_eq!(mesh.name, "Quad");
    assert_eq!(mesh.face_offsets, [0, 3, 6]);
    assert_eq!((mesh.positions.len(), mesh.normals.len()), (4, 6));
    for (a, b) in mesh.positions.iter().zip(&model.meshes[0].positions) {
        assert!((glam::Vec3::from_array(*a) - glam::Vec3::from_array(*b)).length() < 1e-5);
    }
    for (a, b) in mesh.normals.iter().zip(&model.meshes[0].normals) {
        assert!((glam::Vec3::from_array(*a) - glam::Vec3::from_array(*b)).length() < 1e-5);
    }
    assert_eq!(mesh.uvs, model.meshes[0].uvs);
    let names: Vec<&str> = (0..2)
        .map(|face| {
            read.materials[mesh.slots[mesh.slot_of(face) as usize].unwrap()]
                .name
                .as_str()
        })
        .collect();
    assert_eq!(names, ["Red", "Blue paint"]);
    assert!(fbx::read(b"not an fbx file").is_err());
}

/// A single-level KTX2 file of RGBA8 texels, zstd-supercompressed on request.
fn ktx2_file(width: u32, height: u32, rgba: &[u8], zstd: bool) -> Vec<u8> {
    let level = if zstd {
        ruzstd::encoding::compress_to_vec(rgba, ruzstd::encoding::CompressionLevel::Fastest)
    } else {
        rgba.to_vec()
    };
    let mut out = Vec::with_capacity(104 + level.len());
    out.extend_from_slice(ktx2::IDENTIFIER);
    for value in [37, 1, width, height, 0, 0, 1, 1, if zstd { 2 } else { 0 }] {
        out.extend_from_slice(&u32::to_le_bytes(value));
    }
    // No data format descriptor, key/value data or supercompression global data.
    out.extend_from_slice(&[0; 32]);
    for value in [104, level.len() as u64, rgba.len() as u64] {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out.extend_from_slice(&level);
    out
}

#[test]
fn ktx2_levels_decode_and_basis_is_named() {
    let rgba: Vec<u8> = (0..4 * 3 * 2).map(|i| (i * 9) as u8).collect();
    for zstd in [false, true] {
        let file = ktx2_file(3, 2, &rgba, zstd);
        let header = ktx2::header(&file).unwrap();
        assert_eq!((header.width, header.height, header.vk_format), (3, 2, 37));
        let png = ktx2::to_png(&file).unwrap();
        let decoded = ::image::load_from_memory(&png).unwrap().into_rgba8();
        assert_eq!(decoded.dimensions(), (3, 2));
        assert_eq!(decoded.into_raw(), rgba, "zstd {zstd}");
    }
    let mut basis = ktx2_file(3, 2, &rgba, false);
    basis[12..16].copy_from_slice(&0u32.to_le_bytes());
    assert!(
        ktx2::to_png(&basis)
            .unwrap_err()
            .contains("Basis Universal")
    );
    basis[44..48].copy_from_slice(&1u32.to_le_bytes());
    assert!(ktx2::to_png(&basis).unwrap_err().contains("BasisLZ"));
    let mut short = ktx2_file(3, 2, &rgba, false);
    short.truncate(110);
    assert!(ktx2::to_png(&short).is_err());
    assert!(ktx2::to_png(b"png").is_err());
}

/// A one-triangle .gltf whose material samples a KTX2 image with a PNG fallback.
fn textured_gltf(ktx: &[u8]) -> Vec<u8> {
    use base64::Engine;
    let encode = |bytes: &[u8]| base64::engine::general_purpose::STANDARD.encode(bytes);
    let mut buffer = Vec::new();
    for v in [[0f32, 0., 0.], [1., 0., 0.], [0., 1., 0.]] {
        for c in v {
            buffer.extend_from_slice(&c.to_le_bytes());
        }
    }
    let mut png = Vec::new();
    ::image::RgbaImage::from_pixel(2, 2, ::image::Rgba([9, 8, 7, 255]))
        .write_to(
            &mut std::io::Cursor::new(&mut png),
            ::image::ImageFormat::Png,
        )
        .unwrap();
    json!({
        "asset": {"version": "2.0"},
        "extensionsUsed": ["KHR_texture_basisu"],
        "extensionsRequired": ["KHR_texture_basisu"],
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "Tri", "translation": [0.0, 2.0, 0.0]}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "material": 0}]}],
        "materials": [{"name": "Painted", "pbrMetallicRoughness": {
            "baseColorFactor": [0.5, 0.25, 1.0, 1.0], "metallicFactor": 0.75,
            "baseColorTexture": {"index": 0}}}],
        "textures": [{"source": 1, "extensions": {"KHR_texture_basisu": {"source": 0}}}],
        "images": [
            {"name": "paint.ktx2", "uri": format!("data:image/ktx2;base64,{}", encode(ktx))},
            {"name": "paint.png", "uri": format!("data:image/png;base64,{}", encode(&png))}
        ],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
            "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]}],
        "bufferViews": [{"buffer": 0, "byteLength": 36}],
        "buffers": [{"byteLength": 36,
            "uri": format!("data:application/octet-stream;base64,{}", encode(&buffer))}]
    })
    .to_string()
    .into_bytes()
}

#[test]
fn gltf_import_decodes_ktx2_and_falls_back_from_basis() {
    let dir = tempfile::tempdir().unwrap();
    let rgba = [
        255u8, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 1, 2, 3, 255,
    ];
    let ktx = ktx2_file(2, 2, &rgba, true);
    let read = gltf::read(&textured_gltf(&ktx), &|_| Err("no files".into())).unwrap();
    assert_eq!(read.textures.len(), 2);
    assert_eq!(
        read.materials[0].texture,
        Some(0),
        "the KTX2 source is preferred"
    );
    let decoded = ::image::load_from_memory(&read.textures[0].bytes).unwrap();
    assert_eq!(decoded.into_rgba8().into_raw(), rgba);
    // glTF +Y two units up becomes Blender +Z.
    let mut mesh = read.meshes[0].clone();
    mesh.bake();
    assert_eq!(mesh.positions[0], [0., 0., 2.]);
    assert_eq!(mesh.positions[2], [0., 0., 3.]);

    let mut basis = ktx;
    basis[12..16].copy_from_slice(&0u32.to_le_bytes());
    let path = dir.path().join("basis.gltf");
    std::fs::write(&path, textured_gltf(&basis)).unwrap();
    let mut engine = NativeEngine::new().unwrap();
    let result = run(&mut engine, "asset.import", json!({"path": text(&path)})).unwrap();
    let warnings = result["warnings"].to_string();
    assert!(warnings.contains("Basis Universal"), "{warnings}");
    assert_eq!(result["datablocks"]["images"], json!(["paint.png"]));
    assert_eq!(result["datablocks"]["materials"], json!(["Painted"]));
    let object = engine.find(Kind::Object, "Tri").unwrap();
    assert_eq!(
        engine.get_json(object, "location").unwrap(),
        json!([0.0, 0.0, 2.0])
    );
    let image = engine.find(Kind::Image, "paint.png").unwrap();
    assert!(engine.image_packed_bytes(image).unwrap().is_some());

    // Compressed geometry and out-of-range data are refused before anything is built.
    let mut draco: Value = serde_json::from_slice(&textured_gltf(&basis)).unwrap();
    draco["extensionsRequired"] = json!(["KHR_draco_mesh_compression"]);
    let error = gltf::read(draco.to_string().as_bytes(), &|_| Err(String::new())).unwrap_err();
    assert!(error.contains("KHR_draco_mesh_compression"), "{error}");
    let mut short: Value = serde_json::from_slice(&textured_gltf(&basis)).unwrap();
    short["accessors"][0]["count"] = json!(4);
    assert!(gltf::read(short.to_string().as_bytes(), &|_| Err(String::new())).is_err());
    // An accessor of the wrong type or of an absurd size is an error, not a panic.
    let mut typed: Value = serde_json::from_slice(&textured_gltf(&basis)).unwrap();
    typed["meshes"][0]["primitives"][0]["indices"] = json!(0);
    let error = gltf::read(typed.to_string().as_bytes(), &|_| Err(String::new())).unwrap_err();
    assert!(error.contains("indices"), "{error}");
    let before = engine.exact_save().to_vec();
    std::fs::write(&path, short.to_string()).unwrap();
    assert!(run(&mut engine, "asset.import", json!({"path": text(&path)})).is_err());
    assert_eq!(engine.exact_save(), before);
}

#[test]
fn import_builds_materials_slots_and_shading() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("quad.obj");
    let written = obj::write(&quad(), "quad.mtl");
    std::fs::write(&path, written.obj).unwrap();
    std::fs::write(dir.path().join("quad.mtl"), written.mtl.unwrap()).unwrap();
    let mut engine = factory();
    let result = run(&mut engine, "asset.import", json!({"path": text(&path)})).unwrap();
    assert_eq!(result["loaded_count"], 4);
    assert_eq!(
        result["datablocks"]["materials"],
        json!(["Red", "Blue paint"])
    );
    let object = engine.find(Kind::Object, "Quad").unwrap();
    let slots = engine.material_slots(object).unwrap();
    let names: Vec<String> = slots
        .iter()
        .map(|slot| engine.value(slot.unwrap()).unwrap().id_name().to_owned())
        .collect();
    assert_eq!(names, ["Red", "Blue paint"]);
    let geometry = engine.mesh_geometry(object).unwrap();
    assert_eq!(geometry.material_indices, [0, 1]);
    assert_eq!(geometry.uvs.len(), 6);
    // The second triangle is tilted but carries +Z normals: smooth, not flat.
    assert_eq!(geometry.sharp_face, [true, false]);
    // A second import does not reuse names, and the export keeps both groups.
    let again = run(&mut engine, "asset.import", json!({"path": text(&path)})).unwrap();
    assert_eq!(again["datablocks"]["objects"], json!(["Quad.001"]));
    let out = dir.path().join("out.obj");
    let params = json!({"path": text(&out), "objects": ["Quad"]});
    let exported = run(&mut engine, "asset.export", params).unwrap();
    assert_eq!(exported["objects"], json!(["Quad"]));
    let read = obj::read(&std::fs::read(&out).unwrap(), "x", &|name| {
        std::fs::read(dir.path().join(name)).ok()
    })
    .unwrap();
    assert_eq!(read.meshes.len(), 1);
    assert_eq!(read.meshes[0].triangle_count(), 2);
    assert_eq!(read.meshes[0].uvs.len(), 6);
    let red = read.materials.iter().find(|m| m.name == "Red").unwrap();
    assert_eq!(red.base_color, [1., 0., 0., 1.]);
    let used: Vec<&str> = (0..2)
        .map(|face| {
            let mesh = &read.meshes[0];
            read.materials[mesh.slots[mesh.slot_of(face) as usize].unwrap()]
                .name
                .as_str()
        })
        .collect();
    assert_eq!(used, ["Red", "Blue paint"]);
}

fn library_file(dir: &Path) -> std::path::PathBuf {
    let path = dir.join("library.blend");
    let mut engine = factory();
    let material = engine.create(Kind::Material, "Paint").unwrap();
    let cube = engine.find(Kind::Object, "Cube").unwrap();
    engine.append_material(cube, material).unwrap();
    engine.file_save_exact(&path).unwrap();
    path
}

#[test]
fn library_lists_loads_and_tags_catalogs() {
    let dir = tempfile::tempdir().unwrap();
    let library = library_file(dir.path());
    let mut engine = NativeEngine::new().unwrap();
    let listed = run(
        &mut engine,
        "asset.library",
        json!({"path": text(&library)}),
    )
    .unwrap();
    assert_eq!(
        listed["datablocks"]["objects"],
        json!(["Camera", "Light", "Cube"])
    );
    assert_eq!(listed["asset_count"], 0);
    assert_eq!(listed["catalogs"], json!([]));

    let params = json!({"path": text(&library), "datablocks": {"objects": ["Cube"]}});
    let appended = run(&mut engine, "asset.load", params.clone()).unwrap();
    assert_eq!(appended["loaded_count"], 1);
    assert_eq!(appended["link"], false);
    assert_eq!(
        appended["not_in_scene"],
        json!([{"type": "objects", "name": "Cube"}])
    );
    let cube = engine.find(Kind::Object, "Cube").unwrap();
    let slots = engine.material_slots(cube).unwrap();
    let paint = engine.value(slots[0].unwrap()).unwrap();
    assert_eq!(paint.id_name(), "Paint", "the dependency came along");
    assert_eq!(engine.mesh_geometry(cube).unwrap().positions.len(), 8);

    let mut linked = NativeEngine::new().unwrap();
    let mut with = params.clone();
    with["link"] = json!(true);
    let result = run(&mut linked, "asset.load", with.clone()).unwrap();
    assert_eq!(result["libraries"], json!([text(&library)]));
    let cube = linked.find(Kind::Object, "Cube").unwrap();
    assert!(
        linked.set_vec(cube, "location", &[1., 2., 3.]).is_err(),
        "linked data is read-only"
    );
    with["override"] = json!(true);
    let mut overridden = NativeEngine::new().unwrap();
    let result = run(&mut overridden, "asset.load", with).unwrap();
    assert_eq!(result["override"], true);
    assert!(
        result.get("not_in_scene").is_none(),
        "an override is put in the scene"
    );
    let local = overridden.find(Kind::Object, "Cube").unwrap();
    overridden
        .set_vec(local, "location", &[1., 2., 3.])
        .unwrap();

    // Refusals leave the document alone.
    let before = engine.exact_save().to_vec();
    for (params, code) in [
        (
            json!({"path": text(&library), "datablocks": {"objects": ["Nope"]}}),
            ErrorCode::NotFound,
        ),
        (
            json!({"path": text(&library), "datablocks": {"objects": ["Cube"]}, "override": true}),
            ErrorCode::ValidationError,
        ),
        (json!({"path": text(&library)}), ErrorCode::ValidationError),
        (
            json!({"path": text(&dir.path().join("gone.blend")), "datablocks": {"objects": ["Cube"]}}),
            ErrorCode::NotFound,
        ),
        (
            json!({"path": text(&library), "datablocks": {"objects": ["Cube"]}, "assets_only": true}),
            ErrorCode::NotFound,
        ),
    ] {
        assert_eq!(
            run(&mut engine, "asset.load", params).unwrap_err().code,
            code
        );
    }
    assert_eq!(engine.exact_save(), before);

    // Catalogs: one UUID per path, earlier lines kept byte for byte.
    let none = run(
        &mut engine,
        "asset.catalog",
        json!({"path": text(&library)}),
    )
    .unwrap();
    assert_eq!(
        (none["exists"].clone(), none["catalogs"].clone()),
        (json!(false), json!([]))
    );
    let create = json!({"path": text(&library), "create": ["props/crates", "/props/crates/"]});
    let made = run(&mut engine, "asset.catalog", create.clone()).unwrap();
    assert_eq!(made["created"], json!(["props/crates"]));
    let file = dir.path().join(library::CATALOG_FILE);
    let first = std::fs::read_to_string(&file).unwrap();
    assert!(first.contains("VERSION 1"));
    let again = run(&mut engine, "asset.catalog", create).unwrap();
    assert_eq!(again["created"], json!([]));
    assert_eq!(again["catalogs"], made["catalogs"]);
    let more = json!({"path": text(dir.path()), "create": ["sets"]});
    run(&mut engine, "asset.catalog", more).unwrap();
    let second = std::fs::read_to_string(&file).unwrap();
    assert!(second.starts_with(&first) && second.len() > first.len());
    let bad = json!({"path": text(&library), "create": ["a:b"]});
    assert!(run(&mut engine, "asset.catalog", bad).is_err());

    // Tagging marks the data-block as an asset of that catalog.
    let catalogs = ba_blend::linker::catalogs(&library).unwrap();
    let crates = catalogs.iter().find(|c| c.path == "props/crates").unwrap();
    let bytes = std::fs::read(&library).unwrap();
    let tagged = library::tag_asset(&bytes, "objects", "Cube", crates).unwrap();
    assert!(library::tag_asset(&bytes, "objects", "Nope", crates).is_err());
    let mut short = crates.clone();
    short.id.pop();
    assert!(library::tag_asset(&bytes, "objects", "Cube", &short).is_err());
    // A simple name is cut between characters, never inside one.
    let mut wide = crates.clone();
    wide.simple_name = "角".repeat(30);
    let named = library::tag_asset(&bytes, "objects", "Cube", &wide).unwrap();
    let parsed = ba_blend::Blend::parse(&named).unwrap();
    assert_eq!(
        ba_blend::linker::inspect(&parsed, true)[0].catalog,
        "角".repeat(21)
    );
    std::fs::write(&library, &tagged).unwrap();
    let assets = json!({"path": text(&library), "assets_only": true});
    let listed = run(&mut engine, "asset.library", assets).unwrap();
    assert_eq!(listed["datablocks"], json!({"objects": ["Cube"]}));
    assert_eq!(listed["assets"][0]["catalog_id"], json!(crates.id));
    assert_eq!(listed["assets"][0]["catalog"], "props/crates");
    assert_eq!(listed["catalogs"].as_array().unwrap().len(), 2);
    // Retagging moves the asset; the record is reused.
    let sets = catalogs.iter().find(|c| c.path == "sets").unwrap();
    let moved = library::tag_asset(&tagged, "objects", "Cube", sets).unwrap();
    assert_eq!(moved.len(), tagged.len());
    std::fs::write(&library, &moved).unwrap();
    let mut fresh = NativeEngine::new().unwrap();
    let only =
        json!({"path": text(&library), "datablocks": {"objects": ["Cube"]}, "assets_only": true});
    let loaded = run(&mut fresh, "asset.load", only).unwrap();
    assert_eq!(loaded["datablocks"]["objects"], json!(["Cube"]));
    let listing = ba_blend::Blend::parse(fresh.exact_save()).unwrap();
    let entry = ba_blend::linker::inspect(&listing, true);
    assert_eq!(entry.len(), 1);
    assert_eq!(
        (entry[0].catalog_id.as_str(), entry[0].catalog.as_str()),
        (sets.id.as_str(), "sets")
    );
}

fn gradient(width: u32, height: u32) -> ImagePixels {
    let mut rgba = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let u = x as f32 / (width - 1) as f32;
            rgba.extend([u, y as f32 / (height - 1) as f32, 0.25, 1.0]);
        }
    }
    ImagePixels::new(width, height, rgba).unwrap()
}

#[test]
fn image_save_writes_raw_png_and_exr_depths() {
    let dir = tempfile::tempdir().unwrap();
    let mut engine = NativeEngine::new().unwrap();
    let pixels = gradient(5, 3);
    let source = image::encode_png(&pixels, 16).unwrap();
    engine.create_packed_image("Map", "", &source).unwrap();
    for (file, depth, format) in [
        ("a8.png", Some(8), "PNG"),
        ("a16.png", Some(16), "PNG"),
        ("h.exr", Some(16), "OPEN_EXR"),
        ("f.exr", Some(32), "OPEN_EXR"),
        ("d.png", None, "PNG"),
        ("d.exr", None, "OPEN_EXR"),
    ] {
        let path = dir.path().join(file);
        let mut params = json!({"image": "Map", "path": text(&path), "raw": true});
        if let Some(depth) = depth {
            params["bit_depth"] = json!(depth);
        }
        let saved = run(&mut engine, "image.save", params).unwrap();
        assert_eq!(saved["format"], format);
        assert_eq!(saved["bytes"], std::fs::metadata(&path).unwrap().len());
        let decoded = ::image::load_from_memory(&std::fs::read(&path).unwrap()).unwrap();
        let sixteen = matches!(decoded, ::image::DynamicImage::ImageRgba16(_));
        assert_eq!(sixteen, depth == Some(16) && format == "PNG", "{file}");
        let read =
            ba_core::dom::media::decode_image_pixels(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!((read.width, read.height), (5, 3));
        let tolerance = match (format, depth) {
            ("PNG", Some(16)) => 1e-6,
            ("PNG", _) => 0.5 / 255.0 + 1e-6,
            (_, Some(16)) => 1e-3,
            _ => 1e-6,
        };
        let stored = engine
            .image_pixels(engine.find(Kind::Image, "Map").unwrap())
            .unwrap();
        for (a, b) in read.rgba.iter().zip(&stored.rgba) {
            assert!((a - b).abs() <= tolerance, "{file}: {a} vs {b}");
        }
    }
    // Colour-managed: an sRGB image saved to PNG is itself; to EXR it is linear.
    set_view(&mut engine, "Standard");
    let managed = dir.path().join("m.png");
    run(
        &mut engine,
        "image.save",
        json!({"image": "Map", "path": text(&managed)}),
    )
    .unwrap();
    let linear = dir.path().join("m.exr");
    run(
        &mut engine,
        "image.save",
        json!({"image": "Map", "path": text(&linear)}),
    )
    .unwrap();
    let read = ba_core::dom::media::decode_image_pixels(&std::fs::read(&linear).unwrap()).unwrap();
    assert!(
        read.rgba[2] < 0.06,
        "0.25 sRGB is about 0.05 linear: {}",
        read.rgba[2]
    );
    for (params, code) in [
        (
            json!({"image": "Map", "path": text(&dir.path().join("x.png")), "bit_depth": 16}),
            ErrorCode::ValidationError,
        ),
        (
            json!({"image": "Map", "path": text(&dir.path().join("x.png")), "raw": true, "bit_depth": 32}),
            ErrorCode::ValidationError,
        ),
        (
            json!({"image": "Map", "path": text(&dir.path().join("x.exr")), "raw": true, "bit_depth": 8}),
            ErrorCode::ValidationError,
        ),
        (
            json!({"image": "Map", "path": text(&dir.path().join("x.tga"))}),
            ErrorCode::ValidationError,
        ),
        (
            json!({"image": "Nope", "path": text(&dir.path().join("x.png"))}),
            ErrorCode::NotFound,
        ),
        (
            json!({"image": "Map", "path": text(dir.path())}),
            ErrorCode::ValidationError,
        ),
    ] {
        assert_eq!(
            run(&mut engine, "image.save", params).unwrap_err().code,
            code
        );
    }
    assert!(!dir.path().join("x.png").exists());
}

#[test]
fn image_stats_and_diff_measure_files() {
    let dir = tempfile::tempdir().unwrap();
    let mut engine = NativeEngine::new().unwrap();
    let write = |name: &str, value: u8| {
        let path = dir.path().join(name);
        let mut image = ::image::RgbImage::from_pixel(8, 4, ::image::Rgb([value, value, value]));
        image.put_pixel(7, 3, ::image::Rgb([255, 255, 255]));
        image.save(&path).unwrap();
        path
    };
    let (a, b, c) = (
        write("f_0001.png", 10),
        write("f_0002.png", 10),
        write("f_0003.png", 40),
    );
    let stats = run(
        &mut engine,
        "image.stats",
        json!({"path": text(&a), "luma_above": 200, "mask": "r>200"}),
    )
    .unwrap();
    assert_eq!(
        (stats["width"].clone(), stats["height"].clone()),
        (json!(8), json!(4))
    );
    assert_eq!(stats["space"], "srgb8");
    assert_eq!(stats["luma_above"]["pixels"], 1, "{stats}");
    let crop = run(
        &mut engine,
        "image.stats",
        json!({"path": text(&a), "box": [0, 0, 3, 3], "luma_above": 200}),
    )
    .unwrap();
    assert_eq!(crop["luma_above"]["pixels"], 0);
    let batch = run(
        &mut engine,
        "image.stats",
        json!({"paths": [text(&dir.path().join("f_*.png"))]}),
    )
    .unwrap();
    assert_eq!(batch["results"].as_array().unwrap().len(), 3);
    let same = run(
        &mut engine,
        "image.diff",
        json!({"a": text(&a), "b": text(&b)}),
    )
    .unwrap();
    assert_eq!(same["identical"], true);
    let changed = run(
        &mut engine,
        "image.diff",
        json!({"a": text(&a), "b": text(&c), "threshold": 1}),
    )
    .unwrap();
    assert_eq!(changed["changed_pixels"], 31.0);
    let series = run(
        &mut engine,
        "image.diff",
        json!({"sequence": text(&dir.path().join("f_*.png"))}),
    )
    .unwrap();
    let rows = series["results"].as_array().unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(
        (rows[0]["identical"].clone(), rows[1]["identical"].clone()),
        (json!(true), json!(false))
    );
    assert!(run(&mut engine, "image.diff", json!({"sequence": text(&a)})).is_err());
    assert!(
        run(
            &mut engine,
            "image.stats",
            json!({"path": text(&dir.path().join("gone.png"))})
        )
        .is_err()
    );
}

#[test]
fn texture_commands_write_whole_packs() {
    let dir = tempfile::tempdir().unwrap();
    let mut engine = NativeEngine::new().unwrap();
    let photo = dir.path().join("photo.png");
    ::image::RgbaImage::from_fn(96, 64, |x, y| {
        ::image::Rgba([(x * 2) as u8, (y * 3) as u8, ((x ^ y) * 4) as u8, 255])
    })
    .save(&photo)
    .unwrap();
    let out = dir.path().join("tile");
    let params = json!({"image": text(&photo), "box": [8, 8, 71, 55], "size": [48, 32],
        "tileable": true, "pbr": true, "out": text(&out), "meters_per_px": 0.01});
    let extracted = run(&mut engine, "texture.extract", params).unwrap();
    assert_eq!(extracted["size"], json!([48, 32]));
    assert_eq!(extracted["source_size"], json!([96, 64]));
    assert_eq!(extracted["exif_orientation"], 1);
    assert_eq!(
        extracted["maps"],
        json!([
            "albedo.png",
            "normal.png",
            "height.png",
            "roughness.png",
            "cavity.png"
        ])
    );
    for file in extracted["files"].as_array().unwrap() {
        let size = ::image::image_dimensions(file.as_str().unwrap()).unwrap();
        assert_eq!(size, (48, 32));
    }
    assert!(extracted["tile_size_m"][0].as_f64().unwrap() > 0.0);
    let flat = dir.path().join("flat");
    let delit = run(
        &mut engine,
        "texture.delight",
        json!({"image": text(&photo), "out": text(&flat)}),
    )
    .unwrap();
    assert_eq!(delit["maps"], json!(["albedo.png"]));
    assert_eq!(delit["size"], json!([96, 64]));
    // The pack is replaced in place: an existing directory is where it goes.
    let again = run(
        &mut engine,
        "texture.delight",
        json!({"image": text(&photo), "out": text(&flat), "pbr": true}),
    )
    .unwrap();
    assert_eq!(again["files"].as_array().unwrap().len(), 5);
    let onto_file = json!({"image": text(&photo), "out": text(&photo)});
    assert!(run(&mut engine, "texture.delight", onto_file).is_err());
    // A refused request writes no map at all.
    let none = dir.path().join("none");
    for params in [
        json!({"image": text(&photo), "out": text(&none)}),
        json!({"image": text(&photo), "out": text(&none), "box": [0, 0, 9, 9], "quad": [0, 0, 9, 0, 9, 9, 0, 9]}),
        json!({"image": text(&photo), "out": text(&none), "box": [0, 0, 9, 9], "period": 4}),
        json!({"image": text(&dir.path().join("gone.png")), "out": text(&none), "box": [0, 0, 9, 9]}),
    ] {
        let error = run(&mut engine, "texture.extract", params).unwrap_err();
        assert_eq!(error.code, ErrorCode::ValidationError);
    }
    assert!(!none.exists());

    // Project one orthographic view onto a unit quad.
    let mesh = dir.path().join("quad.obj");
    std::fs::write(&mesh, "v -1 -1 0\nv 1 -1 0\nv 1 1 0\nv -1 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nf 1/1 2/2 3/3 4/4\n").unwrap();
    let views = dir.path().join("views.json");
    std::fs::write(
        &views,
        json!([{"image": "photo.png", "eye": [0, 0, 4], "target": [0, 0, 0], "up": [0, 1, 0], "ortho_width": 3}]).to_string(),
    )
    .unwrap();
    let baked = dir.path().join("bake");
    let params =
        json!({"mesh": text(&mesh), "views": text(&views), "out": text(&baked), "size": 512});
    let projected = run(&mut engine, "texture.project", params).unwrap();
    assert_eq!(projected["maps"], json!(["albedo.png", "coverage.png"]));
    assert!(
        projected["coverage_pct"].as_f64().unwrap() > 90.0,
        "{projected}"
    );
}

#[test]
fn publication_replaces_every_file_or_none() {
    let dir = tempfile::tempdir().unwrap();
    let mut files = DirectFiles;
    let (a, b) = (dir.path().join("a.txt"), dir.path().join("b.txt"));
    std::fs::write(&a, "old a").unwrap();
    files
        .publish(vec![
            Output::bytes(&a, b"new a".to_vec()),
            Output::bytes(&b, b"new b".to_vec()),
        ])
        .unwrap();
    assert_eq!(std::fs::read(&a).unwrap(), b"new a");
    // The second destination is a directory: the first is put back.
    let blocked = dir.path().join("blocked");
    std::fs::create_dir(&blocked).unwrap();
    std::fs::write(blocked.join("keep"), "x").unwrap();
    let nested = dir.path().join("made/deep/c.txt");
    let error = files.publish(vec![
        Output::bytes(&a, b"newer a".to_vec()),
        Output::bytes(&nested, b"c".to_vec()),
        Output::bytes(&blocked, b"never".to_vec()),
    ]);
    assert!(error.is_err());
    assert_eq!(std::fs::read(&a).unwrap(), b"new a");
    assert!(
        !dir.path().join("made").exists(),
        "created directories are removed"
    );
    let mut names: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    assert_eq!(names, ["a.txt", "b.txt", "blocked"]);
    assert!(files.destination(&blocked).is_err());
    assert!(files.source(Path::new("")).is_err());
}

#[test]
fn materials_survive_a_scene_round_trip() {
    let mut model = quad();
    model.materials[0].emissive = [2.0, 1.0, 0.0];
    model.materials.push(Material::named("Unused"));
    // A name no ID can carry is shortened, not refused.
    model.materials.push(Material::named("long ".repeat(40)));
    model.materials.push(Material::named(""));
    let mut engine = NativeEngine::new().unwrap();
    let options = scene::BuildOptions {
        merge_vertices: false,
        merge_material_slots: true,
    };
    scene::build(&mut engine, &model, &options).unwrap();
    let selection = scene::Selection {
        objects: vec!["Quad".into()],
        selected_only: false,
        apply_modifiers: true,
    };
    let (read, names) = scene::collect(&engine, &selection).unwrap();
    assert_eq!(names, ["Quad"]);
    assert_eq!(read.materials.len(), 2, "only the materials the mesh uses");
    assert_eq!(read.materials[0].base_color, [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(read.materials[0].emissive, [2.0, 1.0, 0.0]);
    assert_eq!(read.materials[1].roughness, 0.25);
    let mesh = &read.meshes[0];
    assert_eq!(mesh.positions, model.meshes[0].positions);
    assert_eq!(mesh.uvs, model.meshes[0].uvs);
    assert_eq!(mesh.face_slots, [0, 1]);
}

fn set_scene(engine: &mut NativeEngine, key: &str, value: Value) {
    let scene = engine.active_scene().unwrap();
    engine.set_json(scene, key, value).unwrap();
}

fn set_view(engine: &mut NativeEngine, view: &str) {
    set_scene(engine, "view_settings.view_transform", json!(view));
}

/// What Blender 5.3's Image.save_render writes for a float image holding
/// gradient(5, 3) on an sRGB display: RGB rows, top first.
const AGX_GRADIENT: [[u8; 15]; 3] = [
    [
        125, 196, 144, 153, 195, 146, 172, 195, 148, 187, 194, 150, 198, 194, 151,
    ],
    [
        76, 169, 136, 141, 168, 138, 170, 167, 139, 188, 167, 141, 201, 167, 144,
    ],
    [
        0, 42, 131, 133, 38, 137, 178, 49, 135, 200, 67, 133, 214, 83, 133,
    ],
];
/// The same with the Punchy look, exposure 0.5 and gamma 1.2.
const PUNCHY_GRADIENT: [[u8; 15]; 3] = [
    [
        127, 199, 149, 157, 199, 150, 176, 198, 152, 190, 198, 153, 201, 197, 155,
    ],
    [
        69, 173, 141, 145, 172, 142, 174, 172, 143, 191, 172, 145, 203, 172, 148,
    ],
    [
        0, 48, 130, 137, 34, 140, 179, 50, 140, 200, 67, 138, 214, 84, 138,
    ],
];
/// Filmic with the High Contrast look.
const FILMIC_GRADIENT: [[u8; 15]; 3] = [
    [
        0, 220, 149, 149, 220, 149, 190, 220, 149, 209, 220, 149, 220, 220, 149,
    ],
    [
        0, 190, 149, 149, 190, 149, 190, 190, 149, 209, 190, 149, 220, 190, 149,
    ],
    [
        0, 0, 149, 149, 0, 149, 190, 0, 149, 209, 0, 149, 220, 0, 149,
    ],
];

fn assert_rgb_rows(got: &::image::RgbaImage, want: &[[u8; 15]; 3], what: &str) {
    assert_eq!((got.width(), got.height()), (5, 3), "{what}");
    for (y, row) in want.iter().enumerate() {
        for (x, rgb) in row.as_chunks::<3>().0.iter().enumerate() {
            let pixel = got.get_pixel(x as u32, y as u32);
            for channel in 0..3 {
                assert!(
                    pixel[channel].abs_diff(rgb[channel]) <= 1,
                    "{what}: pixel {x},{y} is {pixel:?}, Blender wrote {rgb:?}"
                );
            }
            assert_eq!(pixel[3], 255, "{what}");
        }
    }
}

/// The RGBA8 samples of a baseline TIFF written by image.save.
fn tiff_rgba8(bytes: &[u8]) -> (u32, u32, Vec<u8>) {
    assert_eq!(&bytes[..8], b"II*\0\x08\0\0\0");
    let entries = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    let mut tags = std::collections::BTreeMap::new();
    for entry in bytes[10..10 + entries * 12].as_chunks::<12>().0 {
        let tag = u16::from_le_bytes([entry[0], entry[1]]);
        let value = u32::from_le_bytes([entry[8], entry[9], entry[10], entry[11]]);
        // A SHORT is left-justified in the value field.
        let short = u16::from_le_bytes([entry[2], entry[3]]) == 3;
        tags.insert(tag, if short { value & 0xffff } else { value });
    }
    let bits = tags[&258] as usize;
    assert_eq!(&bytes[bits..bits + 8], [8, 0, 8, 0, 8, 0, 8, 0]);
    assert_eq!(
        (tags[&259], tags[&262], tags[&277], tags[&284], tags[&338]),
        (1, 2, 4, 1, 2),
        "uncompressed chunky RGB with straight alpha"
    );
    assert_eq!(tags[&278], tags[&257], "one strip");
    let (at, len) = (tags[&273] as usize, tags[&279] as usize);
    assert_eq!(at + len, bytes.len());
    (tags[&256], tags[&257], bytes[at..].to_vec())
}

#[test]
fn colour_managed_saves_apply_the_scene_view() {
    let dir = tempfile::tempdir().unwrap();
    let mut engine = NativeEngine::new().unwrap();
    let pixels = gradient(5, 3);
    engine
        .create_packed_image("Map", "", &image::encode_png(&pixels, 8).unwrap())
        .unwrap();
    engine
        .create_packed_image("Hdr", "", &image::encode_exr(&pixels, 32).unwrap())
        .unwrap();
    let save = |engine: &mut NativeEngine, name: &str, file: &str| {
        let path = dir.path().join(file);
        let params = json!({"image": name, "path": text(&path)});
        run(engine, "image.save", params).map(|_| ::image::open(path).unwrap().into_rgba8())
    };
    // The default scene's view is AgX: scene-linear pixels go through it.
    let scene = engine.active_scene().unwrap();
    assert_eq!(
        engine
            .get_json(scene, "view_settings.view_transform")
            .unwrap(),
        "AgX"
    );
    let agx = save(&mut engine, "Hdr", "agx.png").unwrap();
    assert_rgb_rows(&agx, &AGX_GRADIENT, "AgX");
    for file in ["agx.jpg", "agx.webp"] {
        let lossy = save(&mut engine, "Hdr", file).unwrap();
        let (got, want) = (lossy.get_pixel(2, 1), agx.get_pixel(2, 1));
        for channel in 0..3 {
            assert!(got[channel].abs_diff(want[channel]) <= 12, "{file}");
        }
    }
    // A display-referred image is decoded to scene light first.
    let shown = save(&mut engine, "Map", "agx_map.png").unwrap();
    let stored = engine
        .image_pixels(engine.find(Kind::Image, "Map").unwrap())
        .unwrap()
        .rgba8_top_down();
    assert_ne!(shown.as_raw(), &stored);
    set_scene(&mut engine, "view_settings.look", json!("AgX - Punchy"));
    set_scene(&mut engine, "view_settings.exposure", json!(0.5));
    set_scene(&mut engine, "view_settings.gamma", json!(1.2));
    let punchy = save(&mut engine, "Hdr", "punchy.png").unwrap();
    assert_rgb_rows(&punchy, &PUNCHY_GRADIENT, "AgX - Punchy");
    // TIFF holds the same samples as the PNG.
    let tiff = dir.path().join("punchy.tif");
    let saved = run(
        &mut engine,
        "image.save",
        json!({"image": "Hdr", "path": text(&tiff)}),
    )
    .unwrap();
    assert_eq!(saved["format"], "TIFF");
    let (width, height, samples) = tiff_rgba8(&std::fs::read(&tiff).unwrap());
    assert_eq!((width, height), (5, 3));
    assert_eq!(&samples, punchy.as_raw());
    set_scene(&mut engine, "view_settings.exposure", json!(0.0));
    set_scene(&mut engine, "view_settings.gamma", json!(1.0));
    set_view(&mut engine, "Filmic");
    set_scene(&mut engine, "view_settings.look", json!("High Contrast"));
    let filmic = save(&mut engine, "Hdr", "filmic.png").unwrap();
    assert_rgb_rows(&filmic, &FILMIC_GRADIENT, "Filmic");
    set_scene(&mut engine, "view_settings.look", json!("None"));
    // Khronos PBR Neutral is supported by ba-imaging's DisplayView on sRGB.
    {
        let key = "view_settings.view_transform";
        let before = engine.get_json(scene, key).unwrap();
        set_scene(&mut engine, key, json!("Khronos PBR Neutral"));
        for name in ["Map", "Hdr"] {
            let out = save(&mut engine, name, "khronos.png").unwrap();
            assert_eq!(out.dimensions(), (5, 3), "{name} Khronos PBR Neutral");
        }
        set_scene(&mut engine, key, before);
    }
    // What the writer has no transform for is refused by name, for either kind of image.
    for (key, value) in [
        ("view_settings.view_transform", "Unknown View"),
        ("view_settings.look", "Sepia"),
        ("display_settings.display_device", "Display P3"),
    ] {
        let before = engine.get_json(scene, key).unwrap();
        set_scene(&mut engine, key, json!(value));
        for name in ["Map", "Hdr"] {
            let error = save(&mut engine, name, "refused.png").unwrap_err();
            assert_eq!(error.code, ErrorCode::InvalidState, "{name} {value}");
            assert!(error.message.contains(value), "{}", error.message);
            assert!(
                error
                    .fix_hint
                    .as_deref()
                    .unwrap_or_default()
                    .contains("raw")
            );
        }
        // The stored pixels can still be written.
        let raw = dir.path().join("raw.png");
        run(
            &mut engine,
            "image.save",
            json!({"image": "Hdr", "path": text(&raw), "raw": true}),
        )
        .unwrap();
        set_scene(&mut engine, key, before);
    }
    assert!(!dir.path().join("refused.png").exists());
    // Standard: display-referred pixels come back as they are; linear ones are encoded.
    set_view(&mut engine, "Standard");
    let stored = engine
        .image_pixels(engine.find(Kind::Image, "Map").unwrap())
        .unwrap()
        .rgba8_top_down();
    assert_eq!(
        save(&mut engine, "Map", "same.png").unwrap().into_raw(),
        stored
    );
    let encoded = save(&mut engine, "Hdr", "hdr.png").unwrap();
    assert_eq!(
        encoded.get_pixel(0, 0)[2],
        137,
        "0.25 linear is 137 in sRGB"
    );
    // One stop of exposure doubles linear light; an overflowing highlight is white.
    let scene = engine.active_scene().unwrap();
    engine
        .set_json(scene, "view_settings.exposure", json!(1.0))
        .unwrap();
    let brighter = save(&mut engine, "Hdr", "up.png").unwrap();
    assert_eq!(
        brighter.get_pixel(0, 0)[2],
        188,
        "0.5 linear is 188 in sRGB"
    );
    engine
        .set_json(scene, "view_settings.exposure", json!(32.0))
        .unwrap();
    let white = save(&mut engine, "Hdr", "white.png").unwrap();
    assert_eq!(white.get_pixel(4, 0).0, [255, 255, 255, 255]);
    // An image that only names its file is read through the host.
    let external = dir.path().join("external.png");
    std::fs::write(&external, image::encode_png(&pixels, 8).unwrap()).unwrap();
    engine
        .set_json(scene, "view_settings.exposure", json!(0.0))
        .unwrap();
    let linked = engine.create(Kind::Image, "Linked").unwrap();
    engine.set_image_filepath(linked, &text(&external)).unwrap();
    assert_eq!(
        save(&mut engine, "Linked", "linked.png")
            .unwrap()
            .into_raw(),
        stored
    );
}

#[test]
fn malformed_gltf_is_refused_before_it_is_read() {
    let base: Value =
        serde_json::from_slice(&textured_gltf(&ktx2_file(1, 1, &[0; 4], false))).unwrap();
    let read = |json: &Value| gltf::read(json.to_string().as_bytes(), &|_| Err(String::new()));
    let mut stride = base.clone();
    stride["bufferViews"][0]["byteStride"] = json!(4);
    assert!(read(&stride).unwrap_err().contains("byteStride"));
    let mut empty = base.clone();
    empty["accessors"][0]["count"] = json!(0);
    assert!(read(&empty).unwrap_err().contains("no elements"));
    let mut required = base.clone();
    required["extensionsRequired"] = json!(["KHR_meshopt_compression"]);
    assert!(
        read(&required)
            .unwrap_err()
            .contains("KHR_meshopt_compression")
    );
    let mut huge = base.clone();
    huge["nodes"][0]["scale"] = json!([1e25, 1e25, 1e25]);
    huge["nodes"] = json!([{"children": [1], "scale": [1e25, 1e25, 1e25]}, huge["nodes"][0]]);
    assert!(read(&huge).unwrap_err().contains("non-finite"));
    // No scene: the root nodes are drawn. A primitive without UVs keeps the others'.
    let mut plain = base.clone();
    plain.as_object_mut().unwrap().remove("scenes");
    plain.as_object_mut().unwrap().remove("scene");
    let mut buffer = Vec::new();
    for v in [0f32, 0., 0., 1., 0., 0., 0., 1., 0., 0., 0., 1., 0., 0., 1.] {
        buffer.extend_from_slice(&v.to_le_bytes());
    }
    use base64::Engine;
    let data = base64::engine::general_purpose::STANDARD.encode(&buffer);
    plain["buffers"] =
        json!([{"byteLength": 60, "uri": format!("data:application/octet-stream;base64,{data}")}]);
    plain["bufferViews"] =
        json!([{"buffer": 0, "byteLength": 36}, {"buffer": 0, "byteOffset": 36, "byteLength": 24}]);
    let uv = json!({"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2"});
    plain["accessors"].as_array_mut().unwrap().push(uv);
    plain["meshes"][0]["primitives"] = json!([
        {"attributes": {"POSITION": 0, "TEXCOORD_0": 1}},
        {"attributes": {"POSITION": 0}}
    ]);
    let model = read(&plain).unwrap();
    let mesh = &model.meshes[0];
    assert_eq!(mesh.face_count(), 2);
    assert_eq!(
        mesh.uvs[..3],
        [[0., 1.], [1., 1.], [0., 0.]],
        "v is flipped"
    );
    assert_eq!(mesh.uvs[3..], [[0., 0.]; 3]);
    // The same checks guard texture.project's mesh loader.
    assert!(
        gltf::precheck(stride.to_string().as_bytes()).is_ok(),
        "no binary chunk to range-check"
    );
    let mut typed = base.clone();
    typed["meshes"][0]["primitives"][0]["indices"] = json!(0);
    assert!(gltf::precheck(typed.to_string().as_bytes()).is_err());
    // The validator is never reached with an accessor the file has not got.
    let dangling =
        br#"{"asset":{"version":"2.0"},"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}]}"#;
    assert!(
        gltf::read(dangling, &|_| Err(String::new()))
            .unwrap_err()
            .contains("missing accessor")
    );
}

#[test]
fn transforms_names_and_empty_slots_are_kept_honest() {
    // A millimetre, uneven scale still turns normals the right way.
    let mut mesh = Mesh::named("Tiny");
    mesh.positions = vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
    mesh.push_face(&[0, 1, 2]);
    let slanted = glam::Vec3::new(1., 0., 1.).normalize();
    mesh.normals = vec![slanted.to_array(); 3];
    mesh.apply(glam::Mat4::from_scale(glam::Vec3::new(0.005, 0.005, 0.001)));
    let expected = glam::Vec3::new(1., 0., 5.).normalize();
    assert!((glam::Vec3::from_array(mesh.normals[0]) - expected).length() < 1e-5);
    // A sheared transform cannot be location, rotation and scale: it is baked.
    let mut model = quad();
    model.meshes[0].slots = vec![None, Some(1)];
    let sheared = glam::Mat4::from_cols_array(&[
        1., 0., 0., 0., 0.5, 1., 0., 0., 0., 0., 1., 0., 100_000., 0., 0., 1.,
    ]);
    model.meshes[0].set_matrix(sheared);
    let mut engine = NativeEngine::new().unwrap();
    let options = scene::BuildOptions {
        merge_vertices: false,
        merge_material_slots: true,
    };
    let built = scene::build(&mut engine, &model, &options).unwrap();
    let object = engine.find(Kind::Object, "Quad").unwrap();
    assert_eq!(
        engine.get_json(object, "location").unwrap(),
        json!([0.0, 0.0, 0.0])
    );
    let geometry = engine.mesh_geometry(object).unwrap();
    assert_eq!(geometry.positions[2], [100_001.5, 1.0, 0.0]);
    // The face without a material keeps an empty slot; no material is invented.
    assert_eq!(built.datablocks["materials"], ["Red", "Blue paint"]);
    let slots = engine.material_slots(object).unwrap();
    assert!(slots[0].is_none() && slots[1].is_some());
    let selection = scene::Selection {
        objects: vec!["Quad".into()],
        selected_only: false,
        apply_modifiers: true,
    };
    let (read, _) = scene::collect(&engine, &selection).unwrap();
    assert_eq!(read.meshes[0].slots, [None, Some(0)]);
    // An object no scene holds is not an object of the scene.
    let dir = tempfile::tempdir().unwrap();
    let library = library_file(dir.path());
    let load = json!({"path": text(&library), "datablocks": {"objects": ["Cube"]}});
    run(&mut engine, "asset.load", load).unwrap();
    let params = json!({"path": text(&dir.path().join("cube.glb")), "objects": ["Cube"]});
    let error = run(&mut engine, "asset.export", params).unwrap_err();
    assert_eq!(error.code, ErrorCode::NotFound);
    // Names are exact, and a one-ended frame range is checked against the scene's.
    let params = json!({"path": text(&dir.path().join("a.glb")), "frame_start": 500});
    let error = run(&mut engine, "asset.export", params).unwrap_err();
    assert_eq!(error.code, ErrorCode::ValidationError, "{}", error.message);
    let params = json!({"path": text(&dir.path().join("a.usd")), "apply_modifiers": false});
    let error = run(&mut engine, "asset.export", params).unwrap_err();
    assert_eq!(error.code, ErrorCode::ValidationError);
    assert_eq!(
        names(&json!({"objects": ["Hero "]}), "objects").unwrap(),
        ["Hero "]
    );
    assert!(names(&json!({"objects": ["  "]}), "objects").is_err());
}

#[cfg(unix)]
#[test]
fn links_cannot_reach_outside_or_alias_outputs() {
    use std::os::unix::fs::symlink;
    let dir = tempfile::tempdir().unwrap();
    let (inside, outside) = (dir.path().join("pkg"), dir.path().join("secret"));
    std::fs::create_dir_all(&inside).unwrap();
    std::fs::create_dir_all(&outside).unwrap();
    std::fs::write(outside.join("s.mtl"), "newmtl Stolen\nKd 1 0 0\n").unwrap();
    symlink(outside.join("s.mtl"), inside.join("leak.mtl")).unwrap();
    let obj = inside.join("a.obj");
    std::fs::write(&obj, "mtllib leak.mtl\nmtllib ../secret/s.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl Stolen\nf 1 2 3\n").unwrap();
    let mut engine = NativeEngine::new().unwrap();
    let imported = run(&mut engine, "asset.import", json!({"path": text(&obj)})).unwrap();
    assert_eq!(
        imported["warnings"].as_array().unwrap().len(),
        2,
        "{imported}"
    );
    let material = engine.find(Kind::Material, "Stolen").unwrap();
    let tree = engine.node_tree(material).unwrap().unwrap();
    let node = engine
        .nodes(tree)
        .unwrap()
        .into_iter()
        .find(|&n| engine.value(n).unwrap().string("idname") == "ShaderNodeBsdfPrincipled");
    let color = engine.find_socket(node.unwrap(), "Base Color").unwrap();
    assert_ne!(
        engine.get_json(color, "default_value").unwrap()[1],
        json!(0.0),
        "the library was not read"
    );
    // A sidecar that is a link to the export itself, or to nothing, is refused.
    let mut source = factory();
    let out = dir.path().join("out");
    std::fs::create_dir_all(&out).unwrap();
    symlink(out.join("cube.gltf"), out.join("cube.bin")).unwrap();
    let error = run(
        &mut source,
        "asset.export",
        json!({"path": text(&out.join("cube.gltf"))}),
    )
    .unwrap_err();
    assert!(
        error.message.contains("symbolic link") || error.message.contains("own file"),
        "{}",
        error.message
    );
    std::fs::write(out.join("cube.gltf"), "kept").unwrap();
    let error = run(
        &mut source,
        "asset.export",
        json!({"path": text(&out.join("cube.gltf"))}),
    )
    .unwrap_err();
    assert!(error.message.contains("own file"), "{}", error.message);
    assert_eq!(std::fs::read(out.join("cube.gltf")).unwrap(), b"kept");
    // Two outputs under one name never reach the disk.
    let mut files = DirectFiles;
    symlink(out.join("real.txt"), out.join("alias.txt")).unwrap();
    let alias = files.destination(&out.join("alias.txt")).unwrap();
    let both = vec![
        Output::bytes(out.join("real.txt"), b"a".to_vec()),
        Output::bytes(alias, b"b".to_vec()),
    ];
    assert!(files.publish(both).is_err());
    assert!(!out.join("real.txt").exists());
    // A link's own `..` is the filesystem's: it leaves the directory the link
    // is really in, not the one it was reached through.
    let work = dir.path().join("work");
    std::fs::create_dir_all(work.join("releases/v2")).unwrap();
    std::fs::create_dir_all(work.join("releases/shared")).unwrap();
    symlink("releases/v2", work.join("current")).unwrap();
    symlink("../shared/hero.glb", work.join("releases/v2/hero.glb")).unwrap();
    let target = files.destination(&work.join("current/hero.glb")).unwrap();
    files
        .publish(vec![Output::bytes(target, b"glb".to_vec())])
        .unwrap();
    assert_eq!(
        std::fs::read(work.join("releases/shared/hero.glb")).unwrap(),
        b"glb"
    );
    assert!(!work.join("shared").exists());
    // The path it resolved to is a real one: a sidecar lands beside the file.
    let real = std::fs::canonicalize(work.join("releases/shared")).unwrap();
    let resolved = files.destination(&work.join("current/hero.glb")).unwrap();
    assert_eq!(resolved, real.join("hero.glb"));
    assert_eq!(files.destination(&resolved).unwrap(), resolved);
    symlink("../shared/cube.gltf", work.join("releases/v2/cube.gltf")).unwrap();
    std::fs::write(real.join("cube.gltf"), "previous").unwrap();
    let mut scene = factory();
    let link = text(&work.join("current/cube.gltf"));
    run(&mut scene, "asset.export", json!({"path": link})).unwrap();
    assert!(real.join("cube.gltf").is_file() && real.join("cube.bin").is_file());
    assert!(!work.join("shared").exists());
    // The same holds when the link's target directory is still to be made.
    std::fs::create_dir_all(work.join("out")).unwrap();
    std::fs::write(work.join("out/new.glb"), "precious").unwrap();
    symlink("../out/new.glb", work.join("releases/v2/new.glb")).unwrap();
    let target = files.destination(&work.join("current/new.glb")).unwrap();
    let releases = std::fs::canonicalize(work.join("releases")).unwrap();
    assert_eq!(target, releases.join("out/new.glb"));
    files
        .publish(vec![Output::bytes(target, b"glb".to_vec())])
        .unwrap();
    assert_eq!(
        std::fs::read(work.join("out/new.glb")).unwrap(),
        b"precious"
    );
    assert_eq!(
        std::fs::read(work.join("releases/out/new.glb")).unwrap(),
        b"glb"
    );
    // A device is not a file to read to its end.
    assert!(files.read(Path::new("/dev/zero")).is_err());
}

#[test]
fn second_review_regressions() {
    // A scale no float determinant holds is baked, not turned into infinities.
    let mut model = quad();
    for p in &mut model.meshes[0].positions {
        *p = p.map(|v| v * 1e-20);
    }
    model.meshes[0].set_matrix(glam::Mat4::from_scale(glam::Vec3::splat(1e20)));
    let mut engine = NativeEngine::new().unwrap();
    let options = scene::BuildOptions {
        merge_vertices: false,
        merge_material_slots: true,
    };
    scene::build(&mut engine, &model, &options).unwrap();
    let object = engine.find(Kind::Object, "Quad").unwrap();
    let scale = engine.get_json(object, "scale").unwrap();
    assert!(
        scale
            .as_array()
            .unwrap()
            .iter()
            .all(|v| v.as_f64().unwrap().is_finite())
    );
    // A texture option takes as many numbers as it was given.
    let mut png = Vec::new();
    ::image::RgbaImage::new(1, 1)
        .write_to(
            &mut std::io::Cursor::new(&mut png),
            ::image::ImageFormat::Png,
        )
        .unwrap();
    for line in [
        "map_Kd -s 2 2 wood.png",
        "map_Kd -s 2 2 -o 0.5 0.5 -clamp on wood.png",
        "map_Kd wood.png",
    ] {
        let mtl = format!("newmtl Wood\n{line}\n");
        let load = |name: &str| match name {
            "a.mtl" => Some(mtl.clone().into_bytes()),
            "wood.png" => Some(png.clone()),
            _ => None,
        };
        let source = b"mtllib a.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl Wood\nf 1 2 3\n";
        let read = obj::read(source, "x", &load).unwrap();
        assert_eq!(read.textures.len(), 1, "{line}");
        assert!(read.warnings.is_empty(), "{line}: {:?}", read.warnings);
    }
    // Sizes no texture has do not overflow the estimate.
    let mut header = ktx2_file(1, 1, &[0; 4], false);
    header[20..24].copy_from_slice(&0x8000_0000u32.to_le_bytes());
    header[24..28].copy_from_slice(&0x8000_0000u32.to_le_bytes());
    assert_eq!(ktx2::header(&header).unwrap().resident_bytes(), u64::MAX);
    header[12..16].copy_from_slice(&172u32.to_le_bytes());
    header[20..24].copy_from_slice(&1024u32.to_le_bytes());
    header[24..28].copy_from_slice(&1024u32.to_le_bytes());
    assert_eq!(
        ktx2::header(&header).unwrap().resident_bytes(),
        128 * 128 * 16,
        "ASTC 8x8"
    );
    // The binary chunk is range-checked whatever the file calls its buffer.
    let json = json!({
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": 16, "uri": "x.bin"}],
        "bufferViews": [{"buffer": 0, "byteLength": 16, "byteStride": 4}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 2, "type": "VEC3"}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}]
    })
    .to_string();
    let mut glb = b"glTF".to_vec();
    let padded = json.len().next_multiple_of(4);
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&((12 + 8 + padded + 8 + 16) as u32).to_le_bytes());
    glb.extend_from_slice(&(padded as u32).to_le_bytes());
    glb.extend_from_slice(b"JSON");
    glb.extend_from_slice(json.as_bytes());
    glb.resize(20 + padded, b' ');
    glb.extend_from_slice(&16u32.to_le_bytes());
    glb.extend_from_slice(b"BIN\0");
    glb.extend_from_slice(&[0; 16]);
    assert!(gltf::precheck(&glb).unwrap_err().contains("byteStride"));
    // `//` is the open document's directory; names are exact; a long ring is checked.
    let dir = tempfile::tempdir().unwrap();
    library_file(dir.path());
    engine
        .file_set_filepath(Some(&text(&dir.path().join("scene.blend"))))
        .unwrap();
    let listed = run(
        &mut engine,
        "asset.library",
        json!({"path": "//library.blend"}),
    )
    .unwrap();
    assert_eq!(listed["path"], text(&dir.path().join("library.blend")));
    let padded = json!({"path": text(dir.path()), "create": ["/ /"]});
    assert!(run(&mut engine, "asset.catalog", padded).is_err());
    let trimmed = json!({"path": text(dir.path()), "create": [" props/crates "]});
    assert_eq!(
        run(&mut engine, "asset.catalog", trimmed).unwrap()["created"],
        json!(["props/crates"])
    );
    let mut ring = Mesh::named("Ring");
    ring.positions = (0..100).map(|i| [i as f32, 0., 0.]).collect();
    let mut corners: Vec<u32> = (0..100).collect();
    ring.push_face(&corners);
    corners[99] = 0;
    ring.push_face(&corners);
    assert_eq!(ring.sanitize().unwrap(), 1);
    assert_eq!(ring.face_count(), 1);
    // An output's place is the host's to say, with `..` taken by the text.
    let files = DirectFiles;
    let missing = dir.path().join("missing/../out.png");
    assert_eq!(
        files.destination(&missing).unwrap(),
        dir.path().join("out.png")
    );
    assert_eq!(
        files.locate(&dir.path().join("a/./b/")).unwrap(),
        dir.path().join("a/b")
    );
}

#[test]
fn third_review_regressions() {
    let dir = tempfile::tempdir().unwrap();
    // A modifier that moves no vertex still makes the applied export triangles;
    // unapplied, the base polygons are written.
    let mut engine = factory();
    let cube = engine.find(Kind::Object, "Cube").unwrap();
    engine.create_modifier(cube, "TRIANGULATE", "Tri").unwrap();
    let faces = |engine: &mut NativeEngine, apply: bool| {
        let path = dir.path().join(format!("cube-{apply}.obj"));
        let params = json!({"path": text(&path), "apply_modifiers": apply});
        run(engine, "asset.export", params).unwrap();
        let read = obj::read(&std::fs::read(&path).unwrap(), "x", &|_| None).unwrap();
        (read.meshes[0].face_count(), read.meshes[0].triangle_count())
    };
    assert_eq!(faces(&mut engine, true), (12, 12));
    assert_eq!(faces(&mut engine, false), (6, 12));
    let unapplied_glb =
        json!({"path": text(&dir.path().join("cube.glb")), "apply_modifiers": false});
    let exported_unapplied = run(&mut engine, "asset.export", unapplied_glb).unwrap();
    assert_eq!(exported_unapplied["apply_modifiers"], json!(false));
    assert_eq!(exported_unapplied["gltf"]["triangles"], json!(12));
    // `//` is the open document's directory for every path a command takes.
    engine
        .file_set_filepath(Some(&text(&dir.path().join("scene.blend"))))
        .unwrap();
    let exported = run(
        &mut engine,
        "asset.export",
        json!({"path": "//out/rel.stl"}),
    )
    .unwrap();
    assert_eq!(exported["path"], text(&dir.path().join("out/rel.stl")));
    let imported = run(&mut engine, "asset.load", json!({"path": "//out/rel.stl"}));
    assert!(imported.is_err(), "only glTF is loaded by asset.load");
    let glb = run(&mut engine, "export.glb", json!({"path": "//out/rel.glb"})).unwrap();
    assert_eq!(glb["path"], text(&dir.path().join("out/rel.glb")));
    let loaded = run(&mut engine, "asset.load", json!({"path": "//out/rel.glb"})).unwrap();
    assert_eq!(loaded["path"], text(&dir.path().join("out/rel.glb")));
    let mut unsaved = factory();
    let error = run(&mut unsaved, "asset.import", json!({"path": "//x.glb"})).unwrap_err();
    assert_eq!(error.code, ErrorCode::InvalidState);
    // A material library's name stays on its line.
    let written = obj::write(&quad(), "a\nf 9 9 9.mtl");
    let text = String::from_utf8(written.obj).unwrap();
    assert!(text.contains("mtllib a_f 9 9 9.mtl\n"), "{text}");
    // Many materials are found by name, not by scanning.
    let mut many = String::from("v 0 0 0\nv 1 0 0\nv 0 1 0\n");
    for i in 0..20_000 {
        many.push_str(&format!("usemtl m{i}\nf 1 2 3\n"));
    }
    let read = obj::read(many.as_bytes(), "x", &|_| None).unwrap();
    assert_eq!(
        (read.materials.len(), read.meshes[0].face_count()),
        (20_000, 20_000)
    );
    // Any spelling of an attribute a reader accepts is checked.
    let mut spelled: Value =
        serde_json::from_slice(&textured_gltf(&ktx2_file(1, 1, &[0; 4], false))).unwrap();
    spelled["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_00"] = json!(0);
    let error = gltf::read(spelled.to_string().as_bytes(), &|_| Err(String::new())).unwrap_err();
    assert!(error.contains("TEXCOORD_00"), "{error}");
    // A node index a reader would truncate into range is refused.
    let wrapped = json!({"asset": {"version": "2.0"}, "nodes": [{"mesh": 4294967296u64}],
        "meshes": [{"primitives": [{"attributes": {}}]}]});
    assert!(
        gltf::precheck(wrapped.to_string().as_bytes())
            .unwrap_err()
            .contains("missing mesh")
    );
    // A GLB whose header disagrees with its length is not a GLB to trust.
    let mut glb = std::fs::read(dir.path().join("out/rel.glb")).unwrap();
    glb.extend_from_slice(&[0; 4]);
    assert!(gltf::container(&glb).is_err());
}

#[cfg(unix)]
#[test]
fn a_pipe_is_refused_without_opening_it() {
    let dir = tempfile::tempdir().unwrap();
    let pipe = dir.path().join("pipe.glb");
    let name = std::ffi::CString::new(text(&pipe)).unwrap();
    assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
    let mut engine = NativeEngine::new().unwrap();
    let error = run(&mut engine, "asset.import", json!({"path": text(&pipe)})).unwrap_err();
    assert_eq!(error.code, ErrorCode::ValidationError, "{}", error.message);
    // Names that differ only in case are two files where the filesystem says so.
    let mut files = DirectFiles;
    let both = vec![
        Output::bytes(dir.path().join("a.txt"), b"a".to_vec()),
        Output::bytes(dir.path().join("A.txt"), b"b".to_vec()),
    ];
    assert_eq!(files.publish(both).is_ok(), cfg!(not(target_os = "macos")));
}

/// A triangle whose material samples four images.
fn pbr_gltf() -> Vec<u8> {
    use base64::Engine;
    let encode = |bytes: &[u8]| base64::engine::general_purpose::STANDARD.encode(bytes);
    let mut buffer = Vec::new();
    for v in [[0f32, 0., 0.], [1., 0., 0.], [0., 1., 0.]] {
        for c in v {
            buffer.extend_from_slice(&c.to_le_bytes());
        }
    }
    for uv in [[0f32, 0.], [1., 0.], [0., 1.]] {
        for c in uv {
            buffer.extend_from_slice(&c.to_le_bytes());
        }
    }
    let image = |name: &str, rgba: [u8; 4]| {
        let mut png = Vec::new();
        ::image::RgbaImage::from_pixel(2, 2, ::image::Rgba(rgba))
            .write_to(
                &mut std::io::Cursor::new(&mut png),
                ::image::ImageFormat::Png,
            )
            .unwrap();
        json!({"name": name, "uri": format!("data:image/png;base64,{}", encode(&png))})
    };
    json!({
        "asset": {"version": "2.0"},
        "extensionsUsed": ["KHR_materials_emissive_strength"],
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "Tri"}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "material": 0}]}],
        "materials": [{
            "name": "Hull",
            "alphaMode": "BLEND",
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0},
                "metallicRoughnessTexture": {"index": 1}
            },
            "normalTexture": {"index": 2, "scale": 0.5},
            "emissiveTexture": {"index": 3},
            "emissiveFactor": [1.0, 1.0, 1.0],
            "extensions": {"KHR_materials_emissive_strength": {"emissiveStrength": 4.0}}
        }],
        "textures": [{"source": 0}, {"source": 1}, {"source": 2}, {"source": 3}],
        "images": [
            image("albedo", [200, 100, 50, 128]),
            image("orm", [255, 64, 192, 255]),
            image("normal", [128, 128, 255, 255]),
            image("glow", [255, 0, 0, 255])
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]},
            {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2"}
        ],
        "bufferViews": [
            {"buffer": 0, "byteLength": 36},
            {"buffer": 0, "byteOffset": 36, "byteLength": 24}
        ],
        "buffers": [{"byteLength": 60,
            "uri": format!("data:application/octet-stream;base64,{}", encode(&buffer))}]
    })
    .to_string()
    .into_bytes()
}

/// The node an input of `node` is linked from, and the output's identifier.
fn feeds(
    engine: &NativeEngine,
    tree: Handle,
    node: Handle,
    input: &str,
) -> Option<(Handle, String)> {
    let socket = engine.find_socket(node, input).unwrap();
    let link = engine
        .links(tree)
        .unwrap()
        .into_iter()
        .map(|link| engine.value(link).unwrap())
        .find(|link| link.ptr("tosock") == socket.old())?;
    let from = engine
        .nodes(tree)
        .unwrap()
        .into_iter()
        .find(|n| n.old() == link.ptr("fromnode"))?;
    let output = engine
        .outputs(from)
        .unwrap()
        .into_iter()
        .find(|s| s.old() == link.ptr("fromsock"))?;
    let identifier = engine
        .value(output)
        .unwrap()
        .string("identifier")
        .to_owned();
    Some((from, identifier))
}

#[test]
fn gltf_import_wires_pbr_textures_into_the_principled_bsdf() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("hull.gltf");
    std::fs::write(&path, pbr_gltf()).unwrap();
    let mut engine = NativeEngine::new().unwrap();
    let imported = run(&mut engine, "asset.import", json!({"path": text(&path)})).unwrap();
    assert_eq!(
        imported["datablocks"]["images"],
        json!(["albedo", "orm", "normal", "glow"])
    );
    assert!(
        imported.get("warnings").is_none(),
        "every texture has a place: {imported}"
    );
    let material = engine.find(Kind::Material, "Hull").unwrap();
    let tree = engine.node_tree(material).unwrap().unwrap();
    let principled = engine.find_node(tree, "Principled BSDF").unwrap();
    let idname = |node: Handle| engine.value(node).unwrap().string("idname").to_owned();
    let image_of = |node: Handle| {
        assert_eq!(idname(node), "ShaderNodeTexImage");
        let storage = engine.value(node).unwrap().follow("storage").unwrap();
        assert_eq!(storage.ty(), "NodeTexImage");
        let image = engine.ptr(node, "image").unwrap().unwrap();
        let image = engine.value(image).unwrap();
        (
            image.id_name().to_owned(),
            image.string("colorspace_settings.name").to_owned(),
        )
    };
    // Base colour and its alpha come straight from the image.
    let (base, output) = feeds(&engine, tree, principled, "Base Color").unwrap();
    assert_eq!(output, "Color");
    assert_eq!(image_of(base), ("albedo".into(), "sRGB".into()));
    let (alpha, output) = feeds(&engine, tree, principled, "Alpha").unwrap();
    assert_eq!((alpha, output.as_str()), (base, "Alpha"));
    // Roughness is the green and metallic the blue channel of one data image.
    let (separate, output) = feeds(&engine, tree, principled, "Roughness").unwrap();
    assert_eq!(
        (idname(separate).as_str(), output.as_str()),
        ("ShaderNodeSeparateColor", "Green")
    );
    let (metallic, output) = feeds(&engine, tree, principled, "Metallic").unwrap();
    assert_eq!((metallic, output.as_str()), (separate, "Blue"));
    let (packed, _) = feeds(&engine, tree, separate, "Color").unwrap();
    assert_eq!(image_of(packed), ("orm".into(), "Non-Color".into()));
    // The normal map goes through a tangent-space Normal Map node.
    let (map, output) = feeds(&engine, tree, principled, "Normal").unwrap();
    assert_eq!(
        (idname(map).as_str(), output.as_str()),
        ("ShaderNodeNormalMap", "Normal")
    );
    let storage = engine.value(map).unwrap().follow("storage").unwrap();
    assert_eq!(
        (storage.ty(), storage.int("space")),
        ("NodeShaderNormalMap", 0)
    );
    let strength = engine.find_socket(map, "Strength").unwrap();
    assert_eq!(
        engine.get_json(strength, "default_value").unwrap(),
        json!(0.5)
    );
    let (normal, _) = feeds(&engine, tree, map, "Color").unwrap();
    assert_eq!(image_of(normal), ("normal".into(), "Non-Color".into()));
    let (glow, _) = feeds(&engine, tree, principled, "Emission Color").unwrap();
    assert_eq!(image_of(glow), ("glow".into(), "sRGB".into()));
    let emission = engine.find_socket(principled, "Emission Strength").unwrap();
    assert_eq!(
        engine.get_json(emission, "default_value").unwrap(),
        json!(4.0)
    );

    // The document is whole after a save and reload, and reads back as it was imported.
    let saved = engine.exact_save().to_vec();
    let reloaded = NativeEngine::from_bytes(&saved).unwrap();
    let selection = scene::Selection {
        objects: Vec::new(),
        selected_only: false,
        apply_modifiers: true,
    };
    let (model, _) = scene::collect(&reloaded, &selection).unwrap();
    let hull = &model.materials[0];
    let name = |index: Option<usize>| model.textures[index.unwrap()].name.as_str();
    assert_eq!(name(hull.texture), "albedo");
    assert_eq!(name(hull.metallic_roughness_texture), "orm");
    assert_eq!(name(hull.normal_texture), "normal");
    assert_eq!(hull.normal_scale, 0.5);
    assert_eq!(name(hull.emissive_texture), "glow");
    assert_eq!(hull.emissive, [4.0; 3]);
}

#[test]
fn glb_export_names_materials_and_writes_their_pbr_textures() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("hull.gltf");
    std::fs::write(&source, pbr_gltf()).unwrap();
    let mut engine = NativeEngine::new().unwrap();
    run(&mut engine, "asset.import", json!({"path": text(&source)})).unwrap();
    let path = dir.path().join("out.glb");
    let exported = run(
        &mut engine,
        "asset.export",
        json!({"path": text(&path), "objects": ["Tri"]}),
    )
    .unwrap();
    assert!(exported.get("warnings").is_none(), "{exported}");
    assert_eq!(exported["gltf"]["textures"], 4);
    let container = gltf::container(&std::fs::read(&path).unwrap()).unwrap();
    let material = &container.json["materials"][0];
    assert_eq!(material["name"], "Hull");
    let pbr = &material["pbrMetallicRoughness"];
    assert!(pbr["baseColorTexture"]["index"].is_u64());
    assert!(pbr["metallicRoughnessTexture"]["index"].is_u64());
    assert_eq!(
        (&pbr["metallicFactor"], &pbr["roughnessFactor"]),
        (&json!(1.0), &json!(1.0))
    );
    assert_eq!(material["normalTexture"]["scale"], 0.5);
    assert!(material["emissiveTexture"]["index"].is_u64());
    assert_eq!(material["emissiveFactor"], json!([1.0, 1.0, 1.0]));
    assert_eq!(
        material["extensions"]["KHR_materials_emissive_strength"]["emissiveStrength"],
        4.0
    );
    assert_eq!(container.json["images"].as_array().unwrap().len(), 4);
    // The written file reads back as the material that was exported.
    let read = gltf::read(&std::fs::read(&path).unwrap(), &|_| Err("no files".into())).unwrap();
    let hull = &read.materials[0];
    assert_eq!(hull.name, "Hull");
    for index in [
        hull.texture,
        hull.metallic_roughness_texture,
        hull.normal_texture,
        hull.emissive_texture,
    ] {
        assert!(index.is_some());
    }
    assert_eq!(hull.normal_scale, 0.5);
    assert_eq!(hull.emissive, [4.0; 3]);
    // The export.glb report names the same file.
    let qa = dir.path().join("qa.glb");
    run(&mut engine, "export.glb", json!({"path": text(&qa)})).unwrap();
    let container = gltf::container(&std::fs::read(&qa).unwrap()).unwrap();
    assert_eq!(container.json["materials"][0]["name"], "Hull");
}

/// A flat grid of quads, UV-mapped to a base colour image of the given size.
fn textured_grid(engine: &mut NativeEngine, cells: u32, size: (u32, u32)) {
    let mut model = Model::default();
    let material = model.material("Checker");
    let mut png = Vec::new();
    ::image::RgbaImage::from_fn(size.0, size.1, |x, y| {
        ::image::Rgba([(x * 255 / size.0) as u8, (y * 255 / size.1) as u8, 90, 255])
    })
    .write_to(
        &mut std::io::Cursor::new(&mut png),
        ::image::ImageFormat::Png,
    )
    .unwrap();
    model.textures.push(model::Texture {
        name: "checker".into(),
        bytes: png,
    });
    model.materials[material].texture = Some(0);
    let mut mesh = Mesh::named("Grid");
    let side = cells + 1;
    for y in 0..side {
        for x in 0..side {
            mesh.positions
                .push([x as f32, y as f32, ((x * 7 + y * 3) % 5) as f32 * 0.1]);
        }
    }
    for y in 0..cells {
        for x in 0..cells {
            let corners = [
                y * side + x,
                y * side + x + 1,
                (y + 1) * side + x + 1,
                (y + 1) * side + x,
            ];
            mesh.push_face(&corners);
            for corner in corners {
                let (u, v) = (corner % side, corner / side);
                mesh.uvs
                    .push([u as f32 / cells as f32, v as f32 / cells as f32]);
                mesh.normals.push([0., 0., 1.]);
            }
        }
    }
    mesh.slots = vec![Some(material)];
    model.meshes.push(mesh);
    let options = scene::BuildOptions {
        merge_vertices: false,
        merge_material_slots: true,
    };
    scene::build(engine, &model, &options).unwrap();
}

#[test]
fn gltf_export_resizes_textures_and_compresses_geometry() {
    let dir = tempfile::tempdir().unwrap();
    let mut engine = NativeEngine::new().unwrap();
    textured_grid(&mut engine, 24, (64, 32));
    let export = |engine: &mut NativeEngine, file: &str, extra: Value| {
        let path = dir.path().join(file);
        let mut params = extra;
        params["path"] = json!(text(&path));
        params["objects"] = json!(["Grid"]);
        let result = run(engine, "asset.export", params).unwrap();
        (path, result)
    };
    let (plain_path, plain) = export(&mut engine, "plain.glb", json!({}));
    assert_eq!(plain["gltf"]["max_texture_edge"], 64);
    let triangles = plain["gltf"]["triangles"].clone();
    assert_eq!(triangles, 24 * 24 * 2);

    // The longest side comes down to the cap, the aspect kept.
    let (capped_path, capped) = export(&mut engine, "capped.glb", json!({"max_texture_edge": 16}));
    assert_eq!(capped["gltf"]["max_texture_edge"], 16);
    assert_eq!(
        capped["bytes"],
        std::fs::metadata(&capped_path).unwrap().len()
    );
    let read = gltf::read(&std::fs::read(&capped_path).unwrap(), &|_| {
        Err("no files".into())
    })
    .unwrap();
    let image = ::image::load_from_memory(&read.textures[0].bytes).unwrap();
    assert_eq!((image.width(), image.height()), (16, 8));
    assert_eq!(read.triangle_count(), 24 * 24 * 2);
    // A cap the textures already meet leaves the file as it was.
    let (same_path, _) = export(&mut engine, "same.glb", json!({"max_texture_edge": 64}));
    assert_eq!(
        std::fs::read(&same_path).unwrap(),
        std::fs::read(&plain_path).unwrap()
    );

    let uses = |json: &Value, key: &str, name: &str| {
        json[key]
            .as_array()
            .is_some_and(|list| list.iter().any(|entry| entry == name))
    };
    // meshopt: the same accessors, their views compressed, with a fallback buffer.
    let (meshopt_path, meshopt) =
        export(&mut engine, "m.glb", json!({"gltf_compression": "meshopt"}));
    let container = gltf::container(&std::fs::read(&meshopt_path).unwrap()).unwrap();
    for key in ["extensionsUsed", "extensionsRequired"] {
        assert!(
            uses(&container.json, key, "EXT_meshopt_compression"),
            "{key}"
        );
    }
    assert_eq!(meshopt["gltf"]["triangles"], triangles);
    assert!(
        meshopt["bytes"].as_u64() < plain["bytes"].as_u64(),
        "{meshopt} vs {plain}"
    );
    assert_eq!(
        container.json["buffers"][0]["byteLength"].as_u64().unwrap() as usize,
        container.bin.as_ref().unwrap().len()
    );
    // Draco, as separate files, and with the textures capped as well.
    let (draco_path, draco) = export(
        &mut engine,
        "d.gltf",
        json!({"gltf_compression": "draco", "max_texture_edge": 16}),
    );
    let document: Value = serde_json::from_slice(&std::fs::read(&draco_path).unwrap()).unwrap();
    for key in ["extensionsUsed", "extensionsRequired"] {
        assert!(uses(&document, key, "KHR_draco_mesh_compression"), "{key}");
    }
    assert!(
        document["meshes"][0]["primitives"][0]["extensions"]["KHR_draco_mesh_compression"]
            .is_object()
    );
    assert_eq!(draco["gltf"]["triangles"], triangles);
    assert_eq!(draco["gltf"]["max_texture_edge"], 16);
    let sidecar = std::fs::metadata(dir.path().join("d.bin")).unwrap().len();
    assert_eq!(
        document["buffers"][0]["byteLength"].as_u64().unwrap(),
        sidecar
    );
    assert!(sidecar < plain["bytes"].as_u64().unwrap());
}

/// A triangle with two cameras and three punctual lights around it.
fn staged_gltf() -> Vec<u8> {
    let mut document: Value = serde_json::from_slice(&pbr_gltf()).unwrap();
    document["extensionsUsed"] = json!(["KHR_lights_punctual"]);
    document["materials"] = json!([{"name": "Plain"}]);
    for key in ["textures", "images"] {
        document.as_object_mut().unwrap().remove(key);
    }
    document["cameras"] = json!([
        {"name": "Hero", "type": "perspective",
            "perspective": {"yfov": 0.6, "znear": 0.2, "zfar": 50.0, "aspectRatio": 1.5}},
        {"type": "orthographic",
            "orthographic": {"xmag": 3.0, "ymag": 2.0, "znear": 0.5, "zfar": 20.0}}
    ]);
    document["extensions"] = json!({"KHR_lights_punctual": {"lights": [
        {"name": "Bulb", "type": "point", "intensity": 54.35, "color": [1.0, 0.5, 0.25], "range": 9.0},
        {"type": "spot", "intensity": 100.0,
            "spot": {"innerConeAngle": 0.2, "outerConeAngle": 0.5}},
        {"type": "directional", "intensity": 2.0}
    ]}});
    let light = |index: u32| json!({"KHR_lights_punctual": {"light": index}});
    document["nodes"] = json!([
        {"mesh": 0, "name": "Tri"},
        {"camera": 0, "translation": [1.0, 2.0, 3.0]},
        {"camera": 1, "name": "Plan", "translation": [0.0, 10.0, 0.0],
            "rotation": [-0.707_106_77, 0.0, 0.0, 0.707_106_77]},
        {"name": "Rig", "translation": [0.0, 4.0, 0.0], "children": [4, 5]},
        {"extensions": light(0), "translation": [2.0, 0.0, 0.0]},
        {"extensions": light(1), "name": "Key"},
        {"extensions": light(2), "name": "Sun"}
    ]);
    document["scenes"] = json!([{"nodes": [0, 1, 2, 3, 6]}]);
    document.to_string().into_bytes()
}

#[test]
fn gltf_cameras_and_lights_are_imported_and_round_trip() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("stage.gltf");
    std::fs::write(&path, staged_gltf()).unwrap();
    let mut engine = NativeEngine::new().unwrap();
    let imported = run(&mut engine, "asset.import", json!({"path": text(&path)})).unwrap();
    let sorted = |key: &str| {
        let mut names: Vec<String> =
            serde_json::from_value(imported["datablocks"][key].clone()).unwrap();
        names.sort();
        names
    };
    assert_eq!(sorted("cameras"), ["Hero", "Plan"]);
    assert_eq!(sorted("lights"), ["Bulb", "Key", "Sun"]);
    assert!(imported.get("warnings").is_none());
    let bulb_light = engine.find(Kind::Light, "Bulb").unwrap();
    let range = engine
        .get_json(bulb_light, "cutoff_distance")
        .ok()
        .or_else(|| engine.idprop_get(bulb_light, "gltf_light_range").ok())
        .and_then(|v| v.as_f64())
        .unwrap();
    assert!(
        (range - 9.0).abs() < 1e-4,
        "expected range 9.0, got {range}"
    );
    let number = |engine: &NativeEngine, kind: Kind, name: &str, key: &str| {
        let data = engine.find(kind, name).unwrap();
        engine.get_json(data, key).unwrap().as_f64().unwrap()
    };
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-4 * b.abs().max(1.);
    // The field of view is the sensor's height over the lens.
    let hero = engine.find(Kind::Camera, "Hero").unwrap();
    assert_eq!(engine.get_json(hero, "sensor_fit").unwrap(), "VERTICAL");
    let lens = number(&engine, Kind::Camera, "Hero", "lens");
    let sensor = number(&engine, Kind::Camera, "Hero", "sensor_height");
    assert!(close(2. * (sensor / (2. * lens)).atan(), 0.6));
    assert!(close(
        number(&engine, Kind::Camera, "Hero", "clip_start"),
        0.2
    ));
    assert!(close(
        number(&engine, Kind::Camera, "Hero", "clip_end"),
        50.
    ));
    let plan = engine.find(Kind::Camera, "Plan").unwrap();
    assert_eq!(engine.get_json(plan, "type").unwrap(), "ORTHO");
    assert!(close(
        number(&engine, Kind::Camera, "Plan", "ortho_scale"),
        6.
    ));
    // glTF is Y up: (1, 2, 3) is (1, -3, 2) here, and a camera looking down
    // glTF's -Y looks down -Z.
    let object = engine.find(Kind::Object, "Hero").unwrap();
    assert_eq!(
        engine.get_json(object, "location").unwrap(),
        json!([1.0, -3.0, 2.0])
    );
    let object = engine.find(Kind::Object, "Plan").unwrap();
    let rotation = engine.get_json(object, "rotation_euler").unwrap();
    for axis in 0..3 {
        assert!(rotation[axis].as_f64().unwrap().abs() < 1e-5, "{rotation}");
    }
    // Candela and lux become watts at 683 lm/W.
    let pi = std::f64::consts::PI;
    let bulb = engine.find(Kind::Light, "Bulb").unwrap();
    assert_eq!(engine.get_json(bulb, "type").unwrap(), "POINT");
    assert!(close(
        number(&engine, Kind::Light, "Bulb", "energy"),
        54.35 * 4. * pi / 683.
    ));
    assert_eq!(
        engine.get_json(bulb, "color").unwrap(),
        json!([1.0, 0.5, 0.25])
    );
    assert!(close(
        number(&engine, Kind::Light, "Key", "energy"),
        100. * 4. * pi / 683.
    ));
    assert!(close(number(&engine, Kind::Light, "Key", "spot_size"), 1.0));
    assert!(close(
        number(&engine, Kind::Light, "Key", "spot_blend"),
        0.6
    ));
    assert!(close(
        number(&engine, Kind::Light, "Sun", "energy"),
        2. / 683.
    ));
    // A child of the rig stands where its parent's transform puts it.
    let object = engine.find(Kind::Object, "Bulb").unwrap();
    assert_eq!(
        engine.get_json(object, "location").unwrap(),
        json!([2.0, 0.0, 4.0])
    );

    // The writer gives back what was read.
    let out = dir.path().join("out.glb");
    let exported = run(&mut engine, "asset.export", json!({"path": text(&out)})).unwrap();
    let names: Vec<&str> = exported["objects"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    for name in ["Tri", "Hero", "Plan", "Bulb", "Key", "Sun"] {
        assert!(names.contains(&name), "{name}: {names:?}");
    }
    let json = gltf::container(&std::fs::read(&out).unwrap()).unwrap().json;
    let cameras = json["cameras"].as_array().unwrap();
    let hero = cameras.iter().find(|c| c["type"] == "perspective").unwrap();
    assert!(close(hero["perspective"]["yfov"].as_f64().unwrap(), 0.6));
    assert!(close(hero["perspective"]["znear"].as_f64().unwrap(), 0.2));
    let lights = json["extensions"]["KHR_lights_punctual"]["lights"]
        .as_array()
        .unwrap();
    let of = |kind: &str| lights.iter().find(|l| l["type"] == kind).unwrap();
    let peak = |light: &Value| {
        let color = light["color"].as_array().map_or(1., |c| {
            c.iter().filter_map(Value::as_f64).fold(0., f64::max)
        });
        light["intensity"].as_f64().unwrap() * color
    };
    assert!(close(peak(of("point")), 54.35));
    assert!(close(peak(of("directional")), 2.0));
    assert!(close(
        of("spot")["spot"]["outerConeAngle"].as_f64().unwrap(),
        0.5
    ));
    assert!(close(
        of("spot")["spot"]["innerConeAngle"].as_f64().unwrap(),
        0.2
    ));
    let node = json["nodes"]
        .as_array()
        .unwrap()
        .iter()
        .find(|n| n["name"] == "Hero")
        .unwrap();
    let translation: Vec<f64> = node["translation"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_f64)
        .collect();
    assert!(close(translation[0], 1.) && close(translation[1], 2.) && close(translation[2], 3.));
}

#[test]
fn gltf_export_samples_object_motion_over_the_frame_range() {
    let dir = tempfile::tempdir().unwrap();
    let mut engine = factory();
    let cube = engine.find(Kind::Object, "Cube").unwrap();
    let camera = engine.find(Kind::Object, "Camera").unwrap();
    for (frame, x) in [(1.0, 0.0), (5.0, 4.0)] {
        engine.set_vec(cube, "location", &[x, 0., 0.]).unwrap();
        engine
            .keyframe_insert(cube, "location", -1, Some(frame))
            .unwrap();
    }
    let start = engine.get_json(camera, "location").unwrap();
    let start: Vec<f32> = serde_json::from_value(start).unwrap();
    for (frame, lift) in [(1.0, 0.0), (5.0, 2.0)] {
        let moved = [start[0], start[1], start[2] + lift];
        engine.set_vec(camera, "location", &moved).unwrap();
        engine
            .keyframe_insert(camera, "location", -1, Some(frame))
            .unwrap();
    }
    engine.frame_set(3).unwrap();
    let before = engine.exact_save().to_vec();
    let path = dir.path().join("moving.glb");
    let exported = run(
        &mut engine,
        "asset.export",
        json!({"path": text(&path), "frame_start": 1, "frame_end": 5}),
    )
    .unwrap();
    assert!(exported.get("warnings").is_none(), "{exported}");
    assert_eq!(
        engine.exact_save(),
        before,
        "sampling leaves the scene as it was"
    );
    assert_eq!(engine.frame(), 3);
    let bytes = std::fs::read(&path).unwrap();
    let document = ::gltf::Gltf::from_slice(&bytes).unwrap();
    let blob = document.blob.clone().unwrap();
    let animation = document.animations().next().unwrap();
    let fps = 24.0_f32;
    let mut animated = Vec::new();
    for channel in animation.channels() {
        let name = channel.target().node().name().unwrap().to_owned();
        assert_eq!(
            channel.target().property(),
            ::gltf::animation::Property::Translation,
            "{name} only translates"
        );
        let reader = channel.reader(|_| Some(blob.as_slice()));
        let times: Vec<f32> = reader.read_inputs().unwrap().collect();
        assert_eq!(times.len(), 5);
        assert!((times[0] - 1. / fps).abs() < 1e-6 && (times[4] - 5. / fps).abs() < 1e-6);
        let Some(::gltf::animation::util::ReadOutputs::Translations(values)) =
            reader.read_outputs()
        else {
            panic!("translations");
        };
        let values: Vec<[f32; 3]> = values.collect();
        let travel = [
            values[4][0] - values[0][0],
            values[4][1] - values[0][1],
            values[4][2] - values[0][2],
        ];
        // Blender's +X is glTF's +X and its +Z is glTF's +Y.
        let expected = if name == "Cube" {
            [4., 0., 0.]
        } else {
            [0., 2., 0.]
        };
        for axis in 0..3 {
            assert!(
                (travel[axis] - expected[axis]).abs() < 1e-4,
                "{name}: {travel:?}"
            );
        }
        if name == "Cube" {
            // The mesh is written where frame 3 puts it: its node rests there.
            let at_rest = values[2];
            assert!(at_rest.iter().all(|v| v.abs() < 1e-4), "{at_rest:?}");
        }
        animated.push(name);
    }
    animated.sort();
    assert_eq!(animated, ["Camera", "Cube"]);
    // Without motion in the range nothing is written, and the result says so.
    let still = dir.path().join("still.glb");
    let params = json!({"path": text(&still), "objects": ["Light"], "export_animations": true});
    let exported = run(&mut engine, "asset.export", params).unwrap();
    assert!(
        exported["warnings"][0]
            .as_str()
            .unwrap()
            .contains("no object moves")
    );
    let document = ::gltf::Gltf::from_slice(&std::fs::read(&still).unwrap()).unwrap();
    assert_eq!(document.animations().count(), 0);
}

/// The staged scene with its rig turning a quarter about glTF's Y over one
/// second and its first camera rising two units, keyed at 0 and 1 s.
fn animated_gltf() -> Vec<u8> {
    use base64::Engine;
    let mut document: Value = serde_json::from_slice(&staged_gltf()).unwrap();
    let mut data = Vec::new();
    let mut push = |values: &[f32]| {
        let offset = data.len();
        for value in values {
            data.extend_from_slice(&value.to_le_bytes());
        }
        (offset, values.len() * 4)
    };
    let half = std::f32::consts::FRAC_1_SQRT_2;
    let views = [
        push(&[0., 1.]),
        push(&[0., 0., 0., 1., 0., half, 0., half]),
        push(&[1., 2., 3., 1., 4., 3.]),
    ];
    let buffers = document["buffers"].as_array_mut().unwrap();
    buffers.push(json!({
        "byteLength": data.len(),
        "uri": format!(
            "data:application/octet-stream;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(&data)
        ),
    }));
    let first_view = document["bufferViews"].as_array().unwrap().len();
    let first_accessor = document["accessors"].as_array().unwrap().len();
    for (offset, length) in views {
        document["bufferViews"]
            .as_array_mut()
            .unwrap()
            .push(json!({"buffer": 1, "byteOffset": offset, "byteLength": length}));
    }
    let accessors = document["accessors"].as_array_mut().unwrap();
    accessors.push(
        json!({"bufferView": first_view, "componentType": 5126, "count": 2,
        "type": "SCALAR", "min": [0.0], "max": [1.0]}),
    );
    accessors.push(
        json!({"bufferView": first_view + 1, "componentType": 5126, "count": 2,
        "type": "VEC4"}),
    );
    accessors.push(
        json!({"bufferView": first_view + 2, "componentType": 5126, "count": 2,
        "type": "VEC3"}),
    );
    document["animations"] = json!([{
        "name": "Turn",
        "samplers": [
            {"input": first_accessor, "output": first_accessor + 1, "interpolation": "LINEAR"},
            {"input": first_accessor, "output": first_accessor + 2, "interpolation": "LINEAR"}
        ],
        "channels": [
            {"sampler": 0, "target": {"node": 3, "path": "rotation"}},
            {"sampler": 1, "target": {"node": 1, "path": "translation"}}
        ]
    }]);
    document.to_string().into_bytes()
}

#[test]
fn gltf_animation_is_baked_onto_the_objects_it_moves() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("turn.gltf");
    std::fs::write(&path, animated_gltf()).unwrap();
    let mut engine = NativeEngine::new().unwrap();
    let imported = run(&mut engine, "asset.import", json!({"path": text(&path)})).unwrap();
    // The rig's two lights and the camera move; nothing else is keyed.
    assert_eq!(
        imported["datablocks"]["actions"].as_array().unwrap().len(),
        3
    );
    // The keys are evaluated by exporting the motion over its range: one
    // second is 24 frames.
    let out = dir.path().join("out.glb");
    let params = json!({"path": text(&out), "frame_start": 0, "frame_end": 24});
    run(&mut engine, "asset.export", params).unwrap();
    let again = gltf::read(&std::fs::read(&out).unwrap(), &|_| Err("no files".into())).unwrap();
    let positions = |target: model::Target| -> Vec<[f32; 3]> {
        let motion = again
            .motions
            .iter()
            .find(|motion| motion.target == target)
            .unwrap();
        assert_eq!((motion.first_frame, motion.transforms.len()), (0, 25));
        motion
            .transforms
            .iter()
            .map(|t| [t[3], t[7], t[11]])
            .collect()
    };
    let near = |a: [f32; 3], b: [f32; 3]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-3);
    let index = |names: Vec<&str>, name: &str| names.iter().position(|n| *n == name).unwrap();
    let hero = index(
        again.cameras.iter().map(|c| c.name.as_str()).collect(),
        "Hero",
    );
    let hero = positions(model::Target::Camera(hero));
    assert!(near(hero[0], [1., -3., 2.]), "{:?}", hero[0]);
    assert!(near(hero[12], [1., -3., 3.]), "{:?}", hero[12]);
    assert!(near(hero[24], [1., -3., 4.]), "{:?}", hero[24]);
    // The bulb sits two along the rig's X, four up: a quarter turn about the
    // vertical swings it from +X round to +Y.
    let bulb = index(
        again.lights.iter().map(|l| l.name.as_str()).collect(),
        "Bulb",
    );
    let bulb = positions(model::Target::Light(bulb));
    let reach = 2. * std::f32::consts::FRAC_1_SQRT_2;
    assert!(near(bulb[0], [2., 0., 4.]), "{:?}", bulb[0]);
    assert!(near(bulb[12], [reach, reach, 4.]), "{:?}", bulb[12]);
    assert!(near(bulb[24], [0., 2., 4.]), "{:?}", bulb[24]);
}

#[test]
fn fbx_embeds_textures_and_reads_them_back() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("hull.gltf");
    std::fs::write(&source, pbr_gltf()).unwrap();
    let mut engine = NativeEngine::new().unwrap();
    run(&mut engine, "asset.import", json!({"path": text(&source)})).unwrap();
    let path = dir.path().join("hull.fbx");
    let exported = run(
        &mut engine,
        "asset.export",
        json!({"path": text(&path), "objects": ["Tri"]}),
    )
    .unwrap();
    let warnings = exported["warnings"].as_array().unwrap();
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].as_str().unwrap().contains("metallic-roughness"));
    let read = fbx::read(&std::fs::read(&path).unwrap()).unwrap();
    assert!(read.warnings.is_empty(), "{:?}", read.warnings);
    let hull = &read.materials[0];
    let image = |index: Option<usize>| {
        let texture = &read.textures[index.unwrap()];
        let pixel = ::image::load_from_memory(&texture.bytes)
            .unwrap()
            .into_rgba8();
        (texture.name.as_str(), pixel.get_pixel(0, 0).0)
    };
    assert_eq!(image(hull.texture), ("albedo.png", [200, 100, 50, 128]));
    assert_eq!(
        image(hull.normal_texture),
        ("normal.png", [128, 128, 255, 255])
    );
    assert_eq!(image(hull.emissive_texture), ("glow.png", [255, 0, 0, 255]));
    // The images come back wired on import.
    let mut target = NativeEngine::new().unwrap();
    let imported = run(&mut target, "asset.import", json!({"path": text(&path)})).unwrap();
    assert_eq!(
        imported["datablocks"]["images"].as_array().unwrap().len(),
        3
    );
    let material = target.find(Kind::Material, "Hull").unwrap();
    let tree = target.node_tree(material).unwrap().unwrap();
    let principled = target.find_node(tree, "Principled BSDF").unwrap();
    for input in ["Base Color", "Normal", "Emission Color"] {
        assert!(feeds(&target, tree, principled, input).is_some(), "{input}");
    }
}

#[test]
fn gltf_imports_every_animation_as_its_own_action() {
    let dir = tempfile::tempdir().unwrap();
    let mut document: Value = serde_json::from_slice(&animated_gltf()).unwrap();
    // A second animation slides both cameras with the first one's keys.
    let animations = document["animations"].as_array_mut().unwrap();
    let sampler = animations[0]["samplers"][1].clone();
    animations.push(json!({
        "name": "Slide",
        "samplers": [sampler],
        "channels": [
            {"sampler": 0, "target": {"node": 1, "path": "translation"}},
            {"sampler": 0, "target": {"node": 2, "path": "translation"}}
        ]
    }));
    animations.push(json!({"samplers": [], "channels": []}));
    let path = dir.path().join("two.gltf");
    std::fs::write(&path, document.to_string()).unwrap();
    let mut engine = NativeEngine::new().unwrap();
    let imported = run(&mut engine, "asset.import", json!({"path": text(&path)})).unwrap();
    let mut actions: Vec<String> =
        serde_json::from_value(imported["datablocks"]["actions"].clone()).unwrap();
    actions.sort();
    assert_eq!(
        actions,
        [
            "Slide_Hero",
            "Slide_Plan",
            "Turn_Bulb",
            "Turn_Hero",
            "Turn_Key"
        ]
    );
    let playing = |engine: &NativeEngine, name: &str| {
        let object = engine.find(Kind::Object, name).unwrap();
        engine
            .bound_action(object)
            .unwrap()
            .map(|(action, _)| engine.value(action).unwrap().id_name().to_owned())
    };
    // The first animation plays; an object only a later one moves plays none.
    assert_eq!(playing(&engine, "Hero").as_deref(), Some("Turn_Hero"));
    assert_eq!(playing(&engine, "Bulb").as_deref(), Some("Turn_Bulb"));
    assert_eq!(playing(&engine, "Plan"), None);
    for (name, kept) in [
        ("Slide_Hero", true),
        ("Slide_Plan", true),
        ("Turn_Hero", false),
    ] {
        let action = engine.find(Kind::Action, name).unwrap();
        assert_eq!(
            engine.get_json(action, "use_fake_user").unwrap(),
            kept,
            "{name}"
        );
    }
    // What plays is the first animation's motion: the camera rises, it does not slide.
    let out = dir.path().join("out.glb");
    let params = json!({"path": text(&out), "frame_start": 0, "frame_end": 24});
    run(&mut engine, "asset.export", params).unwrap();
    let again = gltf::read(&std::fs::read(&out).unwrap(), &|_| Err("no files".into())).unwrap();
    let hero = again.cameras.iter().position(|c| c.name == "Hero").unwrap();
    let motion = again
        .motions
        .iter()
        .find(|motion| motion.target == model::Target::Camera(hero))
        .unwrap();
    let (first, last) = (motion.transforms[0], motion.transforms[24]);
    assert!((last[11] - first[11] - 2.).abs() < 1e-3 && (last[3] - first[3]).abs() < 1e-3);
    assert_eq!(again.animations, ["Animation"]);
    // Binding the second action makes it the motion.
    let object = engine.find(Kind::Object, "Plan").unwrap();
    let slide = engine.find(Kind::Action, "Slide_Plan").unwrap();
    let hero_object = engine.find(Kind::Object, "Hero").unwrap();
    let slot = engine.bound_action(hero_object).unwrap().unwrap().1;
    engine.bind_action(object, Some((slide, slot))).unwrap();
    assert_eq!(playing(&engine, "Plan").as_deref(), Some("Slide_Plan"));
}

#[test]
fn fbx_round_trips_cameras_lights_and_object_motion() {
    let dir = tempfile::tempdir().unwrap();
    let mut engine = factory();
    let cube = engine.find(Kind::Object, "Cube").unwrap();
    let camera = engine.find(Kind::Object, "Camera").unwrap();
    let light = engine.find(Kind::Light, "Light").unwrap();
    engine.set_json(light, "type", json!("SPOT")).unwrap();
    engine.set_json(light, "spot_size", json!(1.0)).unwrap();
    engine.set_json(light, "spot_blend", json!(0.25)).unwrap();
    engine
        .set_json(light, "color", json!([1.0, 0.5, 0.25]))
        .unwrap();
    engine
        .set_vec(camera, "rotation_euler", &[1.1, 0.2, 0.7])
        .unwrap();
    for (frame, x) in [(1.0, 0.0), (5.0, 4.0)] {
        engine.set_vec(cube, "location", &[x, 0., 0.]).unwrap();
        engine
            .keyframe_insert(cube, "location", -1, Some(frame))
            .unwrap();
        engine.set_vec(camera, "location", &[x, -6., 3.]).unwrap();
        engine
            .keyframe_insert(camera, "location", -1, Some(frame))
            .unwrap();
    }
    engine.frame_set(1).unwrap();
    let selection = scene::Selection {
        objects: Vec::new(),
        selected_only: false,
        apply_modifiers: true,
    };
    let mut expected = Model::default();
    scene::collect_optics(&engine, &selection, &mut expected, &mut Vec::new()).unwrap();
    let path = dir.path().join("stage.fbx");
    let exported = run(
        &mut engine,
        "asset.export",
        json!({"path": text(&path), "frame_start": 1, "frame_end": 5}),
    )
    .unwrap();
    assert_eq!(exported["objects"], json!(["Cube", "Camera", "Light"]));
    assert!(exported.get("warnings").is_none(), "{exported}");

    let read = fbx::read(&std::fs::read(&path).unwrap()).unwrap();
    let near = |a: &[f32], b: &[f32], slack: f32| {
        a.len() == b.len() && a.iter().zip(b).all(|(a, b)| (a - b).abs() <= slack)
    };
    let (camera_in, camera_out) = (&expected.cameras[0], &read.cameras[0]);
    assert_eq!(camera_out.name, "Camera");
    assert!(
        near(&camera_out.transform, &camera_in.transform, 1e-3),
        "{:?} vs {:?}",
        camera_out.transform,
        camera_in.transform
    );
    let fov = |camera: &model::Camera| match camera.projection {
        model::Projection::Perspective { yfov } => yfov,
        other => panic!("{other:?}"),
    };
    assert!(
        (fov(camera_out) - fov(camera_in)).abs() < 1e-4,
        "{camera_out:?}"
    );
    assert!(
        near(&[camera_out.near], &[camera_in.near], 1e-4),
        "{camera_out:?}"
    );
    assert!(near(
        &[camera_out.far.unwrap()],
        &[camera_in.far.unwrap()],
        1e-2
    ));
    let (light_in, light_out) = (&expected.lights[0], &read.lights[0]);
    assert!(
        near(&light_out.transform, &light_in.transform, 1e-3),
        "{:?} vs {:?}",
        light_out.transform,
        light_in.transform
    );
    assert!(near(&light_out.color, &light_in.color, 1e-5));
    assert!(
        (light_out.intensity / light_in.intensity - 1.).abs() < 1e-4,
        "{light_out:?}"
    );
    let (model::LightKind::Spot { inner, outer }, model::LightKind::Spot { inner: a, outer: b }) =
        (light_out.kind, light_in.kind)
    else {
        panic!("{light_out:?}");
    };
    assert!(near(&[inner, outer], &[a, b], 1e-4) && (outer - 0.5).abs() < 1e-4);

    // The cube and the camera move four along X over frames 1 to 5; the light is still.
    assert_eq!(read.animations, ["Animation"]);
    assert_eq!(read.motions.len(), 2);
    for motion in &read.motions {
        assert_eq!(
            (motion.first_frame, motion.transforms.len()),
            (1, 5),
            "{:?}",
            motion.target
        );
        let travel: Vec<f32> = [3, 7, 11]
            .map(|i| motion.transforms[4][i] - motion.transforms[0][i])
            .to_vec();
        assert!(
            near(&travel, &[4., 0., 0.], 1e-3),
            "{:?}: {travel:?}",
            motion.target
        );
        assert!(matches!(
            motion.target,
            model::Target::Mesh(0) | model::Target::Camera(0)
        ));
    }
    // Imported, the motion is an action on each object that moves.
    let mut target = NativeEngine::new().unwrap();
    let imported = run(&mut target, "asset.import", json!({"path": text(&path)})).unwrap();
    let mut actions: Vec<String> =
        serde_json::from_value(imported["datablocks"]["actions"].clone()).unwrap();
    actions.sort();
    assert_eq!(actions, ["Animation_Camera", "Animation_Cube"]);
    assert_eq!(imported["datablocks"]["cameras"], json!(["Camera"]));
    assert_eq!(imported["datablocks"]["lights"], json!(["Light"]));
    let spot = target.find(Kind::Light, "Light").unwrap();
    assert_eq!(target.get_json(spot, "type").unwrap(), "SPOT");
    let energy =
        |engine: &NativeEngine, light| engine.get_json(light, "energy").unwrap().as_f64().unwrap();
    assert!((energy(&target, spot) / energy(&engine, light) - 1.).abs() < 1e-4);
}

#[test]
fn image_save_honours_depth_mode_and_quality_and_tiff_decodes() {
    use base64::Engine;
    let dir = tempfile::tempdir().unwrap();
    let mut engine = NativeEngine::new().unwrap();
    set_view(&mut engine, "Standard");
    let pixels = gradient(48, 32);
    engine
        .create_packed_image("Hdr", "", &image::encode_exr(&pixels, 32).unwrap())
        .unwrap();
    let save = |engine: &mut NativeEngine, name: &str, file: &str| {
        let path = dir.path().join(file);
        run(
            engine,
            "image.save",
            json!({"image": name, "path": text(&path)}),
        )
        .map(|_| path)
    };
    let open = |path: &Path| ::image::open(path).unwrap();
    let plain = save(&mut engine, "Hdr", "plain.png").unwrap();
    assert!(matches!(open(&plain), ::image::DynamicImage::ImageRgba8(_)));
    set_scene(
        &mut engine,
        "render.image_settings.color_depth",
        json!("16"),
    );
    let deep = save(&mut engine, "Hdr", "deep.png").unwrap();
    assert!(matches!(open(&deep), ::image::DynamicImage::ImageRgba16(_)));
    let tiff = save(&mut engine, "Hdr", "deep.tif").unwrap();
    assert!(matches!(open(&tiff), ::image::DynamicImage::ImageRgba16(_)));
    assert_eq!(open(&tiff).to_rgba16(), open(&deep).to_rgba16());
    set_scene(
        &mut engine,
        "render.image_settings.color_mode",
        json!("RGB"),
    );
    let opaque = save(&mut engine, "Hdr", "opaque.png").unwrap();
    assert!(matches!(
        open(&opaque),
        ::image::DynamicImage::ImageRgb16(_)
    ));
    assert_eq!(open(&opaque).to_rgb16(), open(&deep).to_rgb16());
    set_scene(&mut engine, "render.image_settings.color_mode", json!("BW"));
    let refused = save(&mut engine, "Hdr", "grey.png").unwrap_err();
    assert_eq!(refused.code, ErrorCode::InvalidState);
    assert!(refused.message.contains("black and white"));
    set_scene(
        &mut engine,
        "render.image_settings.color_mode",
        json!("RGBA"),
    );
    // A JPEG follows the scene's quality.
    let size = |engine: &mut NativeEngine, quality: u32| {
        set_scene(engine, "render.image_settings.quality", json!(quality));
        let path = save(engine, "Hdr", &format!("q{quality}.jpg")).unwrap();
        std::fs::metadata(path).unwrap().len()
    };
    let (rough, fine) = (size(&mut engine, 10), size(&mut engine, 95));
    assert!(rough < fine, "{rough} vs {fine}");

    // A TIFF image is read: as a document's image, in a glTF and from an FBX.
    let eight = ImagePixels::new(2, 2, [0.2, 0.4, 0.6, 1.0].repeat(4)).unwrap();
    let tiff = image::encode_tiff(&eight, 8).unwrap();
    assert!(image::is_tiff(&tiff));
    engine.create_packed_image("Scan", "", &tiff).unwrap();
    let raw = dir.path().join("scan.png");
    let params = json!({"image": "Scan", "path": text(&raw), "raw": true});
    run(&mut engine, "image.save", params).unwrap();
    assert_eq!(open(&raw).to_rgba8().get_pixel(0, 0).0, [51, 102, 153, 255]);
    let mut document: Value = serde_json::from_slice(&pbr_gltf()).unwrap();
    document["images"][0] = json!({
        "name": "albedo",
        "uri": format!(
            "data:image/tiff;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(&tiff)
        ),
    });
    let read = gltf::read(document.to_string().as_bytes(), &|_| Err("no files".into())).unwrap();
    assert!(read.warnings.is_empty(), "{:?}", read.warnings);
    let albedo = &read.textures[read.materials[0].texture.unwrap()];
    assert!(albedo.bytes.starts_with(b"\x89PNG"));
    let mut model = read.clone();
    model.textures[read.materials[0].texture.unwrap()].bytes = tiff.clone();
    let fbx_path = dir.path().join("scan.fbx");
    fbx::write(&model, &fbx_path).unwrap();
    let back = fbx::read(&std::fs::read(&fbx_path).unwrap()).unwrap();
    let scanned = &back.textures[back.materials[0].texture.unwrap()];
    assert!(scanned.bytes.starts_with(b"\x89PNG") && scanned.name.ends_with(".png"));
    // A glTF file embeds PNG or JPEG only: a document's TIFF goes out as PNG.
    let source = dir.path().join("hull.gltf");
    std::fs::write(&source, pbr_gltf()).unwrap();
    let mut scene = NativeEngine::new().unwrap();
    run(&mut scene, "asset.import", json!({"path": text(&source)})).unwrap();
    let normal = scene.find(Kind::Image, "normal").unwrap();
    scene.set_image_packed_bytes(normal, &tiff).unwrap();
    let out = dir.path().join("out.glb");
    run(&mut scene, "asset.export", json!({"path": text(&out)})).unwrap();
    let json = gltf::container(&std::fs::read(&out).unwrap()).unwrap().json;
    let images = json["images"].as_array().unwrap();
    assert_eq!(images.len(), 4);
    assert!(images.iter().all(|image| image["mimeType"] == "image/png"));
    assert!(json["materials"][0]["normalTexture"]["index"].is_u64());
}

/// A two-triangle strip held by a root joint and a tip joint that the rest
/// pose lifts one unit above where the strip was bound.
fn skinned_gltf() -> Vec<u8> {
    use base64::Engine;
    let mut data: Vec<u8> = Vec::new();
    for v in [[0f32, 0., 0.], [1., 0., 0.], [0., 1., 0.], [1., 1., 0.]] {
        data.extend(v.iter().flat_map(|c| c.to_le_bytes()));
    }
    data.extend([0u8, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]);
    for _ in 0..4 {
        data.extend([1f32, 0., 0., 0.].iter().flat_map(|c| c.to_le_bytes()));
    }
    data.extend([0u16, 1, 2, 1, 3, 2].iter().flat_map(|i| i.to_le_bytes()));
    let identity = glam::Mat4::IDENTITY.to_cols_array();
    let lowered = glam::Mat4::from_translation(glam::Vec3::new(0., -1., 0.)).to_cols_array();
    data.extend(
        identity
            .iter()
            .chain(&lowered)
            .flat_map(|c| c.to_le_bytes()),
    );
    json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": [
            {"mesh": 0, "skin": 0, "name": "Strip"},
            {"name": "Root", "children": [2]},
            {"name": "Tip", "translation": [0.0, 2.0, 0.0]}
        ],
        "skins": [{"name": "Rig", "joints": [1, 2], "inverseBindMatrices": 4}],
        "meshes": [{"primitives": [{
            "attributes": {"POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2}, "indices": 3}]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3",
                "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]},
            {"bufferView": 1, "componentType": 5121, "count": 4, "type": "VEC4"},
            {"bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC4"},
            {"bufferView": 3, "componentType": 5123, "count": 6, "type": "SCALAR"},
            {"bufferView": 4, "componentType": 5126, "count": 2, "type": "MAT4"}
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 48},
            {"buffer": 0, "byteOffset": 48, "byteLength": 16},
            {"buffer": 0, "byteOffset": 64, "byteLength": 64},
            {"buffer": 0, "byteOffset": 128, "byteLength": 12},
            {"buffer": 0, "byteOffset": 140, "byteLength": 128}
        ],
        "buffers": [{"byteLength": data.len(), "uri": format!(
            "data:application/octet-stream;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(&data)
        )}]
    })
    .to_string()
    .into_bytes()
}

#[test]
fn gltf_skeleton_without_a_mesh_imports_empties_and_actions() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("moves.gltf");
    std::fs::write(
        &path,
        json!({
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [
                {"name": "Root", "children": [1]},
                {"name": "Bone", "translation": [0.0, 1.0, 0.0]}
            ],
            "animations": [{
                "name": "Wave",
                "samplers": [{
                    "input": 0,
                    "output": 1,
                    "interpolation": "LINEAR"
                }],
                "channels": [{
                    "sampler": 0,
                    "target": {"node": 1, "path": "translation"}
                }]
            }],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 2, "type": "SCALAR",
                    "min": [0.0], "max": [1.0]},
                {"bufferView": 1, "componentType": 5126, "count": 2, "type": "VEC3"}
            ],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 8},
                {"buffer": 0, "byteOffset": 8, "byteLength": 24}
            ],
            "buffers": [{
                "byteLength": 32,
                "uri": "data:application/octet-stream;base64,AAAAAAAAgD8AAAAAAACAPwAAAAAAAAAAAAAAQAAAAAA="
            }]
        })
        .to_string(),
    )
    .unwrap();
    let mut engine = NativeEngine::new().unwrap();
    let imported = run(&mut engine, "asset.import", json!({"path": text(&path)})).unwrap();
    assert_eq!(imported["datablocks"]["objects"], json!(["Root", "Bone"]));
    assert!(
        imported["datablocks"]["actions"]
            .as_array()
            .is_some_and(|actions| !actions.is_empty()),
        "{imported}"
    );
    let bone = engine.find(Kind::Object, "Bone").unwrap();
    assert_eq!(engine.value(bone).unwrap().int("type"), 0);
    let root = engine.find(Kind::Object, "Root").unwrap();
    assert_eq!(engine.value(root).unwrap().int("type"), 0);
    let out = dir.path().join("out.glb");
    run(
        &mut engine,
        "asset.export",
        json!({"path": text(&out), "export_animations": true}),
    )
    .unwrap();
    let again = gltf::read(&std::fs::read(&out).unwrap(), &|_| Err("no files".into())).unwrap();
    assert_eq!(again.empties.len(), 2, "{again:?}");
    assert!(
        again.empties.iter().any(|empty| empty.name == "Bone"),
        "{:?}",
        again.empties
    );
    assert!(
        again
            .motions
            .iter()
            .any(|motion| matches!(motion.target, model::Target::Empty(_))),
        "{:?}",
        again.motions
    );
}

#[test]
fn gltf_skin_without_a_mesh_imports_as_an_armature() {
    let dir = tempfile::tempdir().unwrap();
    let mut document: Value = serde_json::from_slice(&skinned_gltf()).unwrap();
    document["scenes"][0]["nodes"] = json!([1]);
    document["nodes"][0] = json!({"name": "Strip"});
    document.as_object_mut().unwrap().remove("meshes");
    let path = dir.path().join("rig.gltf");
    std::fs::write(&path, document.to_string()).unwrap();
    let mut engine = NativeEngine::new().unwrap();
    let imported = run(&mut engine, "asset.import", json!({"path": text(&path)})).unwrap();
    assert_eq!(imported["datablocks"]["armatures"], json!(["Rig"]));
    let rig = engine.find(Kind::Object, "Rig").unwrap();
    let armature = engine.ptr(rig, "data").unwrap().unwrap();
    assert_eq!(engine.bones(armature).unwrap().len(), 2);
}

#[test]
fn gltf_skin_is_imported_as_an_armature_with_weights() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("strip.gltf");
    std::fs::write(&path, skinned_gltf()).unwrap();
    let mut engine = NativeEngine::new().unwrap();
    let imported = run(&mut engine, "asset.import", json!({"path": text(&path)})).unwrap();
    assert!(imported.get("warnings").is_none(), "{imported}");
    assert_eq!(imported["datablocks"]["objects"], json!(["Strip", "Rig"]));
    assert_eq!(imported["datablocks"]["armatures"], json!(["Rig"]));
    let rig = engine.find(Kind::Object, "Rig").unwrap();
    let armature = engine.ptr(rig, "data").unwrap().unwrap();
    let bone = |name: &str| {
        let bone = engine
            .value(engine.find_bone(armature, name).unwrap())
            .unwrap();
        (bone.floats::<3>("arm_head"), bone.floats::<3>("arm_tail"))
    };
    // glTF's Y is up: the tip joint rests two above the root, which reaches it.
    assert_eq!(bone("Root"), ([0., 0., 0.], [0., 0., 2.]));
    let (head, tail) = bone("Tip");
    assert_eq!(head, [0., 0., 2.]);
    assert!(
        (tail[2] - 4.).abs() < 1e-5 && tail[0].abs() < 1e-5,
        "{tail:?}"
    );
    let tip = engine.find_bone(armature, "Tip").unwrap();
    let root = engine.find_bone(armature, "Root").unwrap();
    assert_eq!(engine.bone_children(root).unwrap(), [tip]);
    // Each joint is a vertex group; the modifier binds the mesh to the rig.
    let strip = engine.find(Kind::Object, "Strip").unwrap();
    assert_eq!(
        engine.mesh_vertex_group_names(strip).unwrap(),
        ["Root", "Tip"]
    );
    assert_eq!(
        engine.mesh_vertex_group_weights(strip, "Tip").unwrap(),
        [0., 0., 1., 1.]
    );
    assert_eq!(
        engine.mesh_vertex_group_weights(strip, "Root").unwrap(),
        [1., 1., 0., 0.]
    );
    let modifiers = engine.modifiers(strip).unwrap();
    assert_eq!(modifiers.len(), 1);
    assert_eq!(engine.modifier_kind(modifiers[0]).unwrap(), "ARMATURE");
    assert_eq!(engine.ptr(modifiers[0], "object").unwrap(), Some(rig));
    // The vertices stand where the rest pose holds them: the tip's are lifted.
    let geometry = engine.mesh_geometry(strip).unwrap();
    let heights: Vec<f32> = geometry.positions.iter().map(|p| p[2]).collect();
    assert_eq!(heights, [0., 0., 2., 2.]);
    // Exported, the skin, armature joints, inverseBindMatrices and weights round-trip!
    let out = dir.path().join("out.glb");
    let exported = run(&mut engine, "asset.export", json!({"path": text(&out)})).unwrap();
    assert!(
        exported.get("warnings").is_none(),
        "unexpected warnings: {:?}",
        exported.get("warnings")
    );
    let read = gltf::read(&std::fs::read(&out).unwrap(), &|_| Err("no files".into())).unwrap();
    assert_eq!(read.triangle_count(), 2);
    assert_eq!(read.skins.len(), 1, "exported GLB must carry its skin");
    assert_eq!(read.skins[0].joints.len(), 2);
    assert_eq!(read.meshes[0].skin, Some(0));
    let top = read.meshes[0]
        .positions
        .iter()
        .map(|p| p[2])
        .fold(0f32, f32::max);
    assert!((top - 2.).abs() < 1e-5, "{top}");
}

/// A strip one metre wide and high, in centimetres with Y up, bound to a root
/// bone at its foot and a tip bone at its top. `moved` slides the mesh node
/// three metres along X after the binding and keys it sliding further.
fn skinned_fbx(path: &Path, moved: bool) {
    use ufbx_write::{BoneType, Matrix, Scene, Vec3};
    let vec3 = |x: f64, y: f64, z: f64| Vec3 { x, y, z };
    let mut fbx = Scene::new(true).unwrap();
    fbx.set_coordinate_axes(ufbx_write::CoordinateAxes {
        right: ufbx_write::CoordinateAxis::PositiveX,
        up: ufbx_write::CoordinateAxis::PositiveY,
        front: ufbx_write::CoordinateAxis::PositiveZ,
    });
    fbx.set_unit_scale_factor(1.0);
    let node = fbx.create_node("Strip");
    let mesh = fbx.create_mesh("Strip");
    fbx.mesh_set_vertices(
        mesh,
        &[
            vec3(0., 0., 0.),
            vec3(100., 0., 0.),
            vec3(0., 100., 0.),
            vec3(100., 100., 0.),
        ],
    );
    fbx.mesh_set_polygons(mesh, &[0, 1, 3, 2], &[0, 4]).unwrap();
    fbx.mesh_set_normals(
        mesh,
        &[vec3(0., 0., 1.); 4],
        ufbx_write::AttributeMapping::PolygonVertex,
    );
    fbx.mesh_add_instance(mesh, node);
    let root = fbx.create_node("Root");
    let tip = fbx.create_node("Tip");
    fbx.node_set_parent(tip, root);
    fbx.node_set_translation(tip, vec3(0., 100., 0.));
    fbx.create_bone(BoneType::Root, root, "Root");
    fbx.create_bone(BoneType::LimbNode, tip, "Tip");
    let skin = fbx.create_skin_deformer(mesh, "Skin");
    // A cluster holds its bone's world matrix at the binding and the matrix
    // from the mesh to that bone.
    let shifted = |y: f64| {
        let mut matrix = Matrix::IDENTITY;
        matrix.m[13] = y;
        matrix
    };
    for (bone, name, height, vertices) in [(root, "Root", 0., [0, 1]), (tip, "Tip", 100., [2, 3])] {
        let cluster = fbx.create_skin_cluster(skin, bone, name);
        fbx.skin_cluster_set_weights(cluster, &vertices, &[1., 1.])
            .unwrap();
        fbx.skin_cluster_set_link_transform(cluster, shifted(height));
        fbx.skin_cluster_set_transform(cluster, shifted(-height));
    }
    if moved {
        fbx.node_set_translation(node, vec3(300., 0., 0.));
        let stack = fbx.create_anim_stack("Slide");
        let layer = fbx.create_anim_layer(stack, "Layer");
        let slide = fbx.node_animate_translation(node, layer).unwrap();
        for (second, x) in [(0, 300.), (1, 500.)] {
            let time = second * ufbx_write::KTIME_SECOND;
            fbx.anim_add_keyframe_vec3(slide, time, vec3(x, 0., 0.), ufbx_write::KEYFRAME_LINEAR);
        }
        fbx.anim_finish_keyframes(slide);
        fbx.anim_stack_set_time_range(stack, 0, ufbx_write::KTIME_SECOND);
        fbx.set_active_anim_stack(stack);
    }
    fbx.prepare(true);
    assert!(fbx.fatal_error().is_none());
    fbx.save_file(
        path,
        ufbx_write::FBX_VERSION_7400,
        false,
        Some(ufbx_write::BLENDER_COMPAT_CREATOR),
    )
    .unwrap();
}

#[test]
fn fbx_skin_is_imported_as_an_armature_with_weights() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("strip.fbx");
    skinned_fbx(&path, false);
    let mut engine = NativeEngine::new().unwrap();
    let imported = run(&mut engine, "asset.import", json!({"path": text(&path)})).unwrap();
    assert!(imported.get("warnings").is_none(), "{imported}");
    assert_eq!(
        imported["datablocks"]["armatures"],
        json!(["Strip_Armature"])
    );
    let rig = engine.find(Kind::Object, "Strip_Armature").unwrap();
    let armature = engine.ptr(rig, "data").unwrap().unwrap();
    let bone = |name: &str| {
        let bone = engine
            .value(engine.find_bone(armature, name).unwrap())
            .unwrap();
        (bone.floats::<3>("arm_head"), bone.floats::<3>("arm_tail"))
    };
    let near = |a: [f32; 3], b: [f32; 3]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-4);
    // FBX's Y is up: the tip bone is bound a metre above the root, which reaches it.
    let (head, tail) = bone("Root");
    assert!(
        near(head, [0., 0., 0.]) && near(tail, [0., 0., 1.]),
        "{head:?} {tail:?}"
    );
    let (head, tail) = bone("Tip");
    assert!(
        near(head, [0., 0., 1.]) && near(tail, [0., 0., 2.]),
        "{head:?} {tail:?}"
    );
    let strip = engine.find(Kind::Object, "Strip").unwrap();
    assert_eq!(
        engine.mesh_vertex_group_names(strip).unwrap(),
        ["Root", "Tip"]
    );
    assert_eq!(
        engine.mesh_vertex_group_weights(strip, "Tip").unwrap(),
        [0., 0., 1., 1.]
    );
    let modifiers = engine.modifiers(strip).unwrap();
    assert_eq!(engine.modifier_kind(modifiers[0]).unwrap(), "ARMATURE");
    assert_eq!(engine.ptr(modifiers[0], "object").unwrap(), Some(rig));
}

#[test]
fn fbx_skinned_mesh_is_read_at_its_bind_pose_not_where_its_node_went() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("moved.fbx");
    skinned_fbx(&path, true);
    let read = fbx::read(&std::fs::read(&path).unwrap()).unwrap();
    let mesh = &read.meshes[0];
    // The binding holds the strip over its bones, whatever its node did since.
    assert_eq!(mesh.transform, model::IDENTITY);
    let near = |a: [f32; 3], b: [f32; 3]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-4);
    let expected = [[0., 0., 0.], [1., 0., 0.], [0., 0., 1.], [1., 0., 1.]];
    for (position, want) in mesh.positions.iter().zip(expected) {
        assert!(near(*position, want), "{:?}", mesh.positions);
    }
    // FBX's +Z normal faces Blender's -Y.
    assert_eq!(mesh.normals.len(), 4);
    for normal in &mesh.normals {
        assert!(near(*normal, [0., -1., 0.]), "{:?}", mesh.normals);
    }
    let joints = &read.skins[mesh.skin.unwrap()].joints;
    assert!(near(joints[0].head, [0., 0., 0.]) && near(joints[1].head, [0., 0., 1.]));
    // A skinned mesh is placed by its joints: its node's animation is not its motion.
    assert!(read.motions.is_empty(), "{:?}", read.motions);
    assert!(read.bone_motions.is_empty(), "{:?}", read.bone_motions);
    // Imported, mesh and rig stand together at the origin.
    let mut engine = NativeEngine::new().unwrap();
    let imported = run(&mut engine, "asset.import", json!({"path": text(&path)})).unwrap();
    assert!(
        imported["datablocks"].get("actions").is_none(),
        "{imported}"
    );
    let strip = engine.find(Kind::Object, "Strip").unwrap();
    assert_eq!(
        engine.get_json(strip, "location").unwrap(),
        json!([0.0, 0.0, 0.0])
    );
    let geometry = engine.mesh_geometry(strip).unwrap();
    for (position, want) in geometry.positions.iter().zip(expected) {
        assert!(near(*position, want), "{:?}", geometry.positions);
    }
}
#[test]
fn an_unset_view_gamma_does_not_blacken_a_save() {
    let dir = tempfile::tempdir().unwrap();
    let mut engine = NativeEngine::new().unwrap();
    let pixels = gradient(5, 3);
    engine
        .create_packed_image("Hdr", "", &image::encode_exr(&pixels, 32).unwrap())
        .unwrap();
    let save = |engine: &mut NativeEngine, file: &str| {
        let path = dir.path().join(file);
        run(
            engine,
            "image.save",
            json!({"image": "Hdr", "path": text(&path)}),
        )
        .unwrap();
        ::image::open(path).unwrap().into_rgba8()
    };
    let expected = save(&mut engine, "one.png");
    assert!(expected.pixels().any(|pixel| pixel[1] > 100));
    // A scene whose gamma was never written holds zero.
    set_scene(&mut engine, "view_settings.gamma", json!(0.0));
    assert_eq!(save(&mut engine, "zero.png"), expected);
}

#[test]
fn a_mode_without_alpha_writes_opaque_colour_over_black() {
    let dir = tempfile::tempdir().unwrap();
    let mut engine = NativeEngine::new().unwrap();
    set_view(&mut engine, "Standard");
    let half = ::image::RgbaImage::from_pixel(8, 8, ::image::Rgba([200, 100, 50, 128]));
    let mut png = Vec::new();
    half.write_to(
        &mut std::io::Cursor::new(&mut png),
        ::image::ImageFormat::Png,
    )
    .unwrap();
    engine.create_packed_image("Glass", "", &png).unwrap();
    let save = |engine: &mut NativeEngine, file: &str| {
        let path = dir.path().join(file);
        run(
            engine,
            "image.save",
            json!({"image": "Glass", "path": text(&path)}),
        )
        .unwrap();
        ::image::open(path).unwrap()
    };
    // With alpha the colour is straight, as stored.
    for file in ["a.png", "a.tif", "a.webp"] {
        let kept = save(&mut engine, file);
        assert!(kept.color().has_alpha(), "{file}");
        assert_eq!(
            kept.to_rgba8().get_pixel(3, 3).0,
            [200, 100, 50, 128],
            "{file}"
        );
    }
    // Without it the colour is the image over black, once, and nothing is transparent.
    set_scene(
        &mut engine,
        "render.image_settings.color_mode",
        json!("RGB"),
    );
    let over_black = [100, 50, 25];
    for (file, alpha, slack) in [
        ("o.png", false, 0),
        ("o.tif", false, 0),
        ("o.webp", true, 0),
        ("o.jpg", false, 3),
    ] {
        let opaque = save(&mut engine, file);
        assert_eq!(opaque.color().has_alpha(), alpha, "{file}");
        let pixel = opaque.to_rgba8().get_pixel(3, 3).0;
        assert_eq!(pixel[3], 255, "{file}");
        for channel in 0..3 {
            assert!(
                pixel[channel].abs_diff(over_black[channel]) <= slack,
                "{file}: {pixel:?}"
            );
        }
    }
    // A three-channel TIFF names no extra sample.
    let tiff = std::fs::read(dir.path().join("o.tif")).unwrap();
    let entries = u16::from_le_bytes([tiff[8], tiff[9]]) as usize;
    let tags: Vec<u16> = tiff[10..10 + entries * 12]
        .as_chunks::<12>()
        .0
        .iter()
        .map(|entry| u16::from_le_bytes([entry[0], entry[1]]))
        .collect();
    assert!(!tags.contains(&338) && tags.contains(&277), "{tags:?}");
}

#[test]
fn f_c05_ply_srgb_linear_and_no_default_normals() {
    let ascii = b"ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar alpha\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n0 0 0 128 128 128 255\n1 0 0 128 128 128 255\n0 1 0 128 128 128 255\n3 0 1 2\n";
    let mut model = super::ply::read(ascii, "Tri").unwrap();
    let c0 = model.meshes[0].colors[0].1[0];
    assert!((c0[0] - 0.215_860_56).abs() < 1e-4, "c0={c0:?}");
    assert!((c0[3] - 1.0).abs() < 1e-6);

    // Export linear 0.5 -> sRGB 187, no nx/ny/nz properties.
    model.meshes[0].colors[0].1 = vec![[0.5, 0.5, 0.5, 1.0]; 3];
    model.meshes[0].normals = vec![[0.0, 0.0, 1.0]; 3];
    let out = String::from_utf8(super::ply::write(&model, true).unwrap()).unwrap();
    assert!(!out.contains("property float nx"), "out={out}");
    assert!(out.contains("187 187 187 255"), "out={out}");
}

#[test]
fn f_c06_usd_defaults_y_up_and_centimeters() {
    let usda = b"#usda 1.0\ndef Mesh \"Tri\" {\n  int[] faceVertexCounts = [3]\n  int[] faceVertexIndices = [0, 1, 2]\n  point3f[] points = [(0, 0, 0), (100, 0, 0), (0, 100, 0)]\n}\n";
    let mut model = super::usd::read(usda).unwrap();
    model.meshes[0].bake();
    let p = &model.meshes[0].positions;
    assert!((p[1][0] - 1.0).abs() < 1e-4, "p={p:?}");
    assert!(
        p[2][1].abs() < 1e-4 && (p[2][2] - 1.0).abs() < 1e-4,
        "p={p:?}"
    );
}

#[test]
fn f_c25_stl_ear_clips_concave_ngon() {
    let mut mesh = super::model::Mesh::named("L");
    mesh.positions = vec![
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [1.0, 2.0, 0.0],
        [0.0, 2.0, 0.0],
    ];
    mesh.push_face(&[1, 2, 3, 4, 5, 0]);
    let model = super::model::Model {
        meshes: vec![mesh],
        ..Default::default()
    };
    let bytes = stl::write(&model).unwrap();
    assert_eq!(bytes.len(), 84 + 4 * 50);
    for i in 0..4 {
        let off = 84 + i * 50;
        let nz = f32::from_le_bytes(bytes[off + 8..off + 12].try_into().unwrap());
        assert!(nz > 0.99, "triangle {i} inverted: nz={nz}");
    }
}

// ---- Worker 3: multi-action glTF export and performance ----

#[allow(clippy::too_many_arguments)]
fn test_add_f32_accessor(
    bin: &mut Vec<u8>,
    views: &mut Vec<Value>,
    accessors: &mut Vec<Value>,
    values: &[f32],
    kind: &str,
    width: usize,
    bounds: bool,
    target: Option<u32>,
) -> usize {
    bin.resize(bin.len().next_multiple_of(4), 0);
    let offset = bin.len();
    bin.reserve(values.len() * 4);
    for value in values {
        bin.extend_from_slice(&value.to_le_bytes());
    }
    let mut view = json!({
        "buffer": 0,
        "byteOffset": offset,
        "byteLength": values.len() * 4
    });
    if let Some(target) = target {
        view["target"] = json!(target);
    }
    views.push(view);
    let view_index = views.len() - 1;
    let count = values.len() / width;
    let mut accessor = json!({
        "bufferView": view_index,
        "componentType": 5126,
        "count": count,
        "type": kind
    });
    if bounds && count > 0 {
        let mut min = vec![f32::INFINITY; width];
        let mut max = vec![f32::NEG_INFINITY; width];
        for chunk in values.chunks_exact(width) {
            for (component, &value) in chunk.iter().enumerate() {
                min[component] = min[component].min(value);
                max[component] = max[component].max(value);
            }
        }
        accessor["min"] = json!(min);
        accessor["max"] = json!(max);
    }
    accessors.push(accessor);
    accessors.len() - 1
}

fn test_add_u16_accessor(
    bin: &mut Vec<u8>,
    views: &mut Vec<Value>,
    accessors: &mut Vec<Value>,
    values: &[u16],
    kind: &str,
    width: usize,
    target: Option<u32>,
) -> usize {
    bin.resize(bin.len().next_multiple_of(4), 0);
    let offset = bin.len();
    bin.reserve(values.len() * 2);
    for value in values {
        bin.extend_from_slice(&value.to_le_bytes());
    }
    let mut view = json!({
        "buffer": 0,
        "byteOffset": offset,
        "byteLength": values.len() * 2
    });
    if let Some(target) = target {
        view["target"] = json!(target);
    }
    views.push(view);
    let view_index = views.len() - 1;
    accessors.push(json!({
        "bufferView": view_index,
        "componentType": 5123,
        "count": values.len() / width,
        "type": kind
    }));
    accessors.len() - 1
}

fn big_skinned_glb() -> Vec<u8> {
    const JOINTS: usize = 53;
    const CLIPS: usize = 55;
    const PRIMS: usize = 3;
    const VERTS: usize = 360;
    let mut bin = Vec::new();
    let mut views = Vec::new();
    let mut accessors = Vec::new();
    let mut materials = Vec::new();
    let mut primitives = Vec::new();
    for prim in 0..PRIMS {
        materials.push(json!({
            "name": format!("Mat{prim}"),
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.8
            }
        }));
        let mut positions = Vec::with_capacity(VERTS * 3);
        let mut joints = Vec::with_capacity(VERTS * 4);
        let mut weights = Vec::with_capacity(VERTS * 4);
        let mut indices = Vec::with_capacity(VERTS);
        for vertex in 0..VERTS {
            let joint = (vertex * JOINTS / VERTS) as u16;
            let x = prim as f32 * 0.6 + (vertex % 7) as f32 * 0.05;
            let y = vertex as f32 * JOINTS as f32 / VERTS as f32;
            let z = (vertex % 5) as f32 * 0.05;
            positions.extend([x, y, z]);
            joints.extend([joint, 0, 0, 0]);
            weights.extend([1.0_f32, 0.0, 0.0, 0.0]);
            indices.push(vertex as u16);
        }
        let position = test_add_f32_accessor(
            &mut bin,
            &mut views,
            &mut accessors,
            &positions,
            "VEC3",
            3,
            true,
            Some(34962),
        );
        let joint_accessor = test_add_u16_accessor(
            &mut bin,
            &mut views,
            &mut accessors,
            &joints,
            "VEC4",
            4,
            Some(34962),
        );
        let weight_accessor = test_add_f32_accessor(
            &mut bin,
            &mut views,
            &mut accessors,
            &weights,
            "VEC4",
            4,
            false,
            Some(34962),
        );
        let index_accessor = test_add_u16_accessor(
            &mut bin,
            &mut views,
            &mut accessors,
            &indices,
            "SCALAR",
            1,
            Some(34963),
        );
        primitives.push(json!({
            "attributes": {
                "POSITION": position,
                "JOINTS_0": joint_accessor,
                "WEIGHTS_0": weight_accessor
            },
            "indices": index_accessor,
            "material": prim
        }));
    }
    let mut ibm = Vec::with_capacity(JOINTS * 16);
    for joint in 0..JOINTS {
        let mut matrix = [
            1.0_f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        matrix[13] = -(joint as f32);
        ibm.extend_from_slice(&matrix);
    }
    let ibm_accessor = test_add_f32_accessor(
        &mut bin,
        &mut views,
        &mut accessors,
        &ibm,
        "MAT4",
        16,
        false,
        None,
    );
    let times = [0.0_f32, 1.0 / 24.0];
    let time_accessor = test_add_f32_accessor(
        &mut bin,
        &mut views,
        &mut accessors,
        &times,
        "SCALAR",
        1,
        true,
        None,
    );
    let mut animations = Vec::with_capacity(CLIPS);
    for clip in 0..CLIPS {
        let mut samplers = Vec::with_capacity(JOINTS * 3);
        let mut channels = Vec::with_capacity(JOINTS * 3);
        for joint in 0..JOINTS {
            let clip_f = clip as f32;
            let joint_f = joint as f32;
            let base_t = [
                0.01 * clip_f,
                if joint == 0 {
                    0.0
                } else {
                    1.0 + 0.001 * joint_f
                },
                0.0,
            ];
            let translation = [
                base_t[0],
                base_t[1],
                base_t[2],
                base_t[0] + 0.5,
                base_t[1],
                base_t[2],
            ];
            let angle0 = 0.01 * clip_f + 0.001 * joint_f;
            let angle1 = angle0 + 0.2;
            let rotation = [
                0.0_f32,
                (angle0 * 0.5).sin(),
                0.0,
                (angle0 * 0.5).cos(),
                0.0,
                (angle1 * 0.5).sin(),
                0.0,
                (angle1 * 0.5).cos(),
            ];
            let base_s = [1.0 + 0.01 * clip_f, 1.0 + 0.001 * joint_f, 1.0];
            let scale = [
                base_s[0],
                base_s[1],
                base_s[2],
                base_s[0] + 0.02,
                base_s[1],
                base_s[2],
            ];
            for (path, kind, width, values) in [
                ("translation", "VEC3", 3_usize, translation.as_slice()),
                ("rotation", "VEC4", 4_usize, rotation.as_slice()),
                ("scale", "VEC3", 3_usize, scale.as_slice()),
            ] {
                let output = test_add_f32_accessor(
                    &mut bin,
                    &mut views,
                    &mut accessors,
                    values,
                    kind,
                    width,
                    false,
                    None,
                );
                samplers.push(json!({
                    "input": time_accessor,
                    "output": output,
                    "interpolation": "LINEAR"
                }));
                channels.push(json!({
                    "sampler": samplers.len() - 1,
                    "target": {"node": 1 + joint, "path": path}
                }));
            }
        }
        animations.push(json!({
            "name": format!("Clip_{clip:02}"),
            "channels": channels,
            "samplers": samplers
        }));
    }
    let mut nodes = vec![json!({"mesh": 0, "skin": 0, "name": "Body"})];
    for joint in 0..JOINTS {
        let mut node = json!({"name": format!("J{joint:02}")});
        if joint > 0 {
            node["translation"] = json!([0.0, 1.0, 0.0]);
        }
        if joint + 1 < JOINTS {
            node["children"] = json!([joint + 2]);
        }
        nodes.push(node);
    }
    let joints: Vec<usize> = (0..JOINTS).map(|joint| joint + 1).collect();
    let root = json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": nodes,
        "meshes": [{"name": "Body", "primitives": primitives}],
        "materials": materials,
        "skins": [{
            "name": "Rig",
            "joints": joints,
            "inverseBindMatrices": ibm_accessor,
            "skeleton": 1
        }],
        "animations": animations,
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": bin.len()}]
    });
    gltf::pack(&root, &bin).unwrap()
}

fn two_clip_object_gltf() -> Vec<u8> {
    use base64::Engine;
    let mut document: Value = serde_json::from_slice(&pbr_gltf()).unwrap();
    let times = [0.0_f32, 1.0];
    let first = [0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0];
    let second = [0.0_f32, 1.0, 0.0, 0.0, 2.0, 0.0];
    let mut data = Vec::new();
    let views = {
        let mut add = |values: &[f32]| -> (usize, usize) {
            let offset = data.len();
            for value in values {
                data.extend_from_slice(&value.to_le_bytes());
            }
            (offset, values.len() * 4)
        };
        [add(&times), add(&first), add(&second)]
    };
    document["buffers"].as_array_mut().unwrap().push(json!({
        "byteLength": data.len(),
        "uri": format!(
            "data:application/octet-stream;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(&data)
        )
    }));
    let view_base = document["bufferViews"].as_array().unwrap().len();
    let accessor_base = document["accessors"].as_array().unwrap().len();
    for (offset, length) in views {
        document["bufferViews"].as_array_mut().unwrap().push(json!({
            "buffer": 1,
            "byteOffset": offset,
            "byteLength": length
        }));
    }
    let accessors = document["accessors"].as_array_mut().unwrap();
    accessors.push(json!({
        "bufferView": view_base,
        "componentType": 5126,
        "count": 2,
        "type": "SCALAR",
        "min": [0.0],
        "max": [1.0]
    }));
    accessors.push(json!({
        "bufferView": view_base + 1,
        "componentType": 5126,
        "count": 2,
        "type": "VEC3"
    }));
    accessors.push(json!({
        "bufferView": view_base + 2,
        "componentType": 5126,
        "count": 2,
        "type": "VEC3"
    }));
    document["animations"] = json!([
        {
            "name": "Walk",
            "samplers": [{
                "input": accessor_base,
                "output": accessor_base + 1,
                "interpolation": "LINEAR"
            }],
            "channels": [{
                "sampler": 0,
                "target": {"node": 0, "path": "translation"}
            }]
        },
        {
            "name": "Jump",
            "samplers": [{
                "input": accessor_base,
                "output": accessor_base + 2,
                "interpolation": "LINEAR"
            }],
            "channels": [{
                "sampler": 0,
                "target": {"node": 0, "path": "translation"}
            }]
        }
    ]);
    document.to_string().into_bytes()
}

#[test]
fn gltf_export_55_clips_53_joints_multi_action_is_fast_and_round_trips() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("characters.glb");
    std::fs::write(&source, big_skinned_glb()).unwrap();
    let mut engine = NativeEngine::new().unwrap();
    let imported = run(&mut engine, "asset.import", json!({"path": text(&source)})).unwrap();
    assert_eq!(
        imported["datablocks"]["actions"].as_array().unwrap().len(),
        55
    );
    assert_eq!(
        imported["datablocks"]["armatures"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    let out = dir.path().join("out.glb");
    let started = std::time::Instant::now();
    let exported = run(
        &mut engine,
        "asset.export",
        json!({
            "path": text(&out),
            "export_animations": true,
            "export_animation_mode": "ACTIONS"
        }),
    )
    .unwrap();
    let elapsed = started.elapsed();
    println!("55-clip glTF export took {:.3}s", elapsed.as_secs_f64());
    assert!(
        elapsed.as_secs_f64() < 10.0,
        "glTF multi-action export was too slow: {:.3}s (result elapsed_ms={})",
        elapsed.as_secs_f64(),
        exported["elapsed_ms"]
    );
    let bytes = std::fs::read(&out).unwrap();
    let container = gltf::container(&bytes).unwrap();
    assert_eq!(container.json["animations"].as_array().unwrap().len(), 55);
    assert_eq!(
        container.json["skins"][0]["joints"]
            .as_array()
            .unwrap()
            .len(),
        53
    );
    assert_eq!(
        container.json["meshes"][0]["primitives"]
            .as_array()
            .unwrap()
            .len(),
        3
    );
    let document = ::gltf::Gltf::from_slice(&bytes).unwrap();
    let total_channels: usize = document
        .animations()
        .map(|animation| animation.channels().count())
        .sum();
    assert_eq!(total_channels, 55 * 53 * 3);
    let blob = document.blob.clone().unwrap();
    let animation = document
        .animations()
        .find(|animation| animation.name() == Some("Clip_05"))
        .expect("Clip_05 animation");
    let translation = animation
        .channels()
        .find(|channel| {
            channel.target().node().name() == Some("J05")
                && channel.target().property() == ::gltf::animation::Property::Translation
        })
        .unwrap();
    let reader = translation.reader(|_| Some(blob.as_slice()));
    let times: Vec<f32> = reader.read_inputs().unwrap().collect();
    let Some(::gltf::animation::util::ReadOutputs::Translations(values)) = reader.read_outputs()
    else {
        panic!("expected translation output");
    };
    let values: Vec<[f32; 3]> = values.collect();
    assert_eq!(times.len(), 2);
    assert!(times[0].abs() < 1e-6);
    assert!((times[1] - 1.0 / 24.0).abs() < 1e-5);
    let expected_t0 = [0.05_f32, 1.005, 0.0];
    let expected_t1 = [0.55_f32, 1.005, 0.0];
    for axis in 0..3 {
        assert!(
            (values[0][axis] - expected_t0[axis]).abs() < 1e-3,
            "t0 {values:?}"
        );
        assert!(
            (values[1][axis] - expected_t1[axis]).abs() < 1e-3,
            "t1 {values:?}"
        );
    }
    let rotation = animation
        .channels()
        .find(|channel| {
            channel.target().node().name() == Some("J05")
                && channel.target().property() == ::gltf::animation::Property::Rotation
        })
        .unwrap();
    let reader = rotation.reader(|_| Some(blob.as_slice()));
    let Some(::gltf::animation::util::ReadOutputs::Rotations(values)) = reader.read_outputs()
    else {
        panic!("expected rotation output");
    };
    let rotations: Vec<[f32; 4]> = values.into_f32().collect();
    let angle0 = 0.01_f32 * 5.0 + 0.001 * 5.0;
    let expected_q0 = [0.0_f32, (angle0 * 0.5).sin(), 0.0, (angle0 * 0.5).cos()];
    let dot: f32 = rotations[0]
        .iter()
        .zip(expected_q0)
        .map(|(a, b)| a * b)
        .sum();
    assert!((dot.abs() - 1.0).abs() < 1e-3, "rotation {rotations:?}");
    let scale = animation
        .channels()
        .find(|channel| {
            channel.target().node().name() == Some("J05")
                && channel.target().property() == ::gltf::animation::Property::Scale
        })
        .unwrap();
    let reader = scale.reader(|_| Some(blob.as_slice()));
    let Some(::gltf::animation::util::ReadOutputs::Scales(values)) = reader.read_outputs() else {
        panic!("expected scale output");
    };
    let scales: Vec<[f32; 3]> = values.collect();
    assert!((scales[0][0] - 1.05).abs() < 1e-3, "scale {scales:?}");
    assert!((scales[1][0] - 1.07).abs() < 1e-3, "scale {scales:?}");
}

#[test]
fn gltf_animation_modes_active_scene_and_nla() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("two_clips.gltf");
    std::fs::write(&source, two_clip_object_gltf()).unwrap();
    let mut engine = NativeEngine::new().unwrap();
    let imported = run(&mut engine, "asset.import", json!({"path": text(&source)})).unwrap();
    assert_eq!(
        imported["datablocks"]["actions"].as_array().unwrap().len(),
        2
    );
    let export = |engine: &mut NativeEngine, name: &str, mut params: Value| -> (Value, Value) {
        let path = dir.path().join(name);
        params["path"] = json!(text(&path));
        let result = run(engine, "asset.export", params).unwrap();
        let container = gltf::container(&std::fs::read(&path).unwrap()).unwrap();
        (result, container.json)
    };
    let (_, default_json) = export(
        &mut engine,
        "default.glb",
        json!({"export_animations": true}),
    );
    assert_eq!(default_json["animations"].as_array().unwrap().len(), 2);
    let (_, actions_json) = export(
        &mut engine,
        "actions.glb",
        json!({"export_animations": true, "export_animation_mode": "ACTIONS"}),
    );
    let actions = actions_json["animations"].as_array().unwrap();
    assert_eq!(actions.len(), 2);
    let mut names: Vec<&str> = actions
        .iter()
        .filter_map(|animation| animation["name"].as_str())
        .collect();
    names.sort();
    assert_eq!(names, ["Jump", "Walk"]);
    let (_, active_json) = export(
        &mut engine,
        "active.glb",
        json!({"export_animations": true, "export_animation_mode": "ACTIVE_ACTIONS"}),
    );
    let active = active_json["animations"].as_array().unwrap();
    assert_eq!(active.len(), 1);
    assert_eq!(active[0]["name"], "Walk_Tri");
    let (_, scene_json) = export(
        &mut engine,
        "scene.glb",
        json!({
            "export_animations": true,
            "export_animation_mode": "SCENE",
            "frame_start": 0,
            "frame_end": 24
        }),
    );
    let scene = scene_json["animations"].as_array().unwrap();
    assert_eq!(scene.len(), 1);
    assert_eq!(scene[0]["name"], "Animation");
    assert!(
        scene[0]["channels"]
            .as_array()
            .unwrap()
            .iter()
            .any(|channel| channel["target"]["path"] == "translation")
    );
    let (result, nla_json) = export(
        &mut engine,
        "nla.glb",
        json!({"export_animations": true, "export_animation_mode": "NLA_TRACKS"}),
    );
    assert!(
        nla_json
            .get("animations")
            .and_then(Value::as_array)
            .is_none_or(|animations| animations.is_empty())
    );
    assert!(result.get("warnings").is_none(), "{result}");
}

#[test]
fn gltf_vertex_colors_round_trip_and_modes() {
    let dir = tempfile::tempdir().unwrap();
    let mut engine = NativeEngine::new().unwrap();
    let mesh_data = engine.create(Kind::Mesh, "Painted").unwrap();
    let _object = engine.create_object("Painted", Some(mesh_data)).unwrap();
    engine
        .mesh_replace(
            mesh_data,
            &ba_core::dom::mesh::MeshGeometry {
                positions: vec![
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [1.0, 1.0, 0.0],
                    [0.0, 1.0, 0.0],
                ],
                edges: Vec::new(),
                face_offsets: vec![0, 4],
                corner_verts: vec![0, 1, 2, 3],
                uvs: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
                material_indices: Vec::new(),
                sharp_face: Vec::new(),
                sharp_edge: Vec::new(),
            },
        )
        .unwrap();
    let palette = [
        ("COLOR_0", [1.0_f32, 0.0, 0.0, 1.0]),
        ("COLOR_1", [0.0, 1.0, 0.0, 1.0]),
        ("COLOR_2", [0.0, 0.0, 1.0, 1.0]),
    ];
    for (name, color) in palette {
        let mut flat = Vec::new();
        for _ in 0..4 {
            flat.extend_from_slice(&color);
        }
        engine
            .mesh_attribute_set(
                mesh_data,
                name,
                ba_core::dom::MeshAttributeDomain::Corner,
                ba_core::dom::MeshAttributeType::FloatColor,
                ba_core::dom::MeshAttributeValues::Floats(&flat),
            )
            .unwrap();
    }
    let out = dir.path().join("colors.glb");
    run(
        &mut engine,
        "asset.export",
        json!({"path": text(&out), "objects": ["Painted"]}),
    )
    .unwrap();
    let bytes = std::fs::read(&out).unwrap();
    let container = gltf::container(&bytes).unwrap();
    let attributes = &container.json["meshes"][0]["primitives"][0]["attributes"];
    for index in 0..3 {
        assert!(
            attributes.get(format!("COLOR_{index}").as_str()).is_some(),
            "missing COLOR_{index}: {attributes}"
        );
    }
    let mut imported = NativeEngine::new().unwrap();
    run(&mut imported, "asset.import", json!({"path": text(&out)})).unwrap();
    let object = imported.find(Kind::Object, "Painted").unwrap();
    let mesh = imported.mesh_read(object).unwrap();
    assert_eq!(mesh.colors.len(), 3);
    for (layer, (_, expected)) in mesh.colors.iter().zip(palette) {
        assert!(layer.values.len() >= 4, "{layer:?}");
        for (got, want) in layer.values[0].iter().zip(expected) {
            assert!(
                (*got - want).abs() < 1e-4,
                "{}: {:?}",
                layer.name,
                layer.values[0]
            );
        }
    }
    let none = dir.path().join("none.glb");
    run(
        &mut engine,
        "asset.export",
        json!({
            "path": text(&none),
            "objects": ["Painted"],
            "export_vertex_color": "NONE"
        }),
    )
    .unwrap();
    let none_json = gltf::container(&std::fs::read(&none).unwrap())
        .unwrap()
        .json;
    let none_attributes = &none_json["meshes"][0]["primitives"][0]["attributes"];
    for index in 0..3 {
        assert!(
            none_attributes
                .get(format!("COLOR_{index}").as_str())
                .is_none(),
            "unexpected COLOR_{index}: {none_attributes}"
        );
    }
    let named = dir.path().join("named.glb");
    run(
        &mut engine,
        "asset.export",
        json!({
            "path": text(&named),
            "objects": ["Painted"],
            "export_vertex_color": "NAME",
            "export_vertex_color_name": "COLOR_1",
            "export_all_vertex_colors": false
        }),
    )
    .unwrap();
    let named_bytes = std::fs::read(&named).unwrap();
    let named_json = gltf::container(&named_bytes).unwrap().json;
    let named_attributes = &named_json["meshes"][0]["primitives"][0]["attributes"];
    assert!(named_attributes.get("COLOR_0").is_some());
    assert!(named_attributes.get("COLOR_1").is_none());
    let mut named_engine = NativeEngine::new().unwrap();
    run(
        &mut named_engine,
        "asset.import",
        json!({"path": text(&named)}),
    )
    .unwrap();
    let named_object = named_engine.find(Kind::Object, "Painted").unwrap();
    let named_mesh = named_engine.mesh_read(named_object).unwrap();
    assert_eq!(named_mesh.colors.len(), 1);
    assert!((named_mesh.colors[0].values[0][1] - 1.0).abs() < 1e-4);
}
