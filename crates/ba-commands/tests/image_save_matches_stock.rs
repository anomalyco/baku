//! image.save writes an Image as stock Blender 5.3's Image.save_render writes it, with the scene's
//! file format set to the path's first: a baked colour atlas (HDR emission, AgX with a look, to
//! sRGB) as PNG, OpenEXR, JPEG, WebP and TIFF, and a baked Non-Color normal map (written as it
//! is) as PNG. ba bakes, saves the .blend, and stock opens it, bakes the same and saves with
//! save_render: the baked floats are the same, every file is byte for byte stock's (the TIFF's
//! DateTime, when it was written, aside), the PNGs'
//! and JPEG's decoded pixels are equal (AE=0) and so are the EXRs' floats, which are the bake's.
//! The scene and the image are unchanged, and a script's Image.save/save_render refusal names
//! ba.image.save. Cycles CPU bakes at 32x32; needs stock Blender (BA_STOCK_BLENDER, default
//! ~/opt/blender/blender).

use crate::support;
use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, CommandError, ErrorCode};
use ba_spec::{SpecRegistry, validate_params};
use crate::support::shared_engine;
use serde_json::{Value, json};
use std::path::Path;
use std::process::Command;

/// A UV sphere whose emission is its UVs at strength 4 (HDR), baked (EMIT) into Atlas, a float
/// colour image, and its object-space normals baked (NORMAL) into NormalMap, a Non-Color float
/// image; AgX with the Punchy look, to sRGB.
const SCENE: &str = r#"
const s = C.scene;
s.render.engine = 'CYCLES'; s.cycles.samples = 1; s.cycles.device = 'CPU';
s.view_settings.view_transform = 'AgX'; s.view_settings.look = 'AgX - Punchy';
s.display_settings.display_device = 'sRGB';
await bpy.ops.mesh.primitive_uv_sphere_add({segments: 16, ring_count: 8});
const ob = C.view_layer.objects.active;
const mat = D.materials.new('Bake'); mat.use_nodes = true; ob.data.materials.append(mat);
const nt = mat.node_tree;
for (const n of Array.from(nt.nodes)) nt.nodes.remove(n);
const out = nt.nodes.new('ShaderNodeOutputMaterial');
const em = nt.nodes.new('ShaderNodeEmission');
const uv = nt.nodes.new('ShaderNodeTexCoord');
em.inputs['Strength'].default_value = 4.0;
nt.links.new(uv.outputs['UV'], em.inputs['Color']);
nt.links.new(em.outputs['Emission'], out.inputs['Surface']);
const atlas = D.images.new('Atlas', 32, 32, {alpha: true, float_buffer: true});
const normal = D.images.new('NormalMap', 32, 32, {alpha: false, float_buffer: true});
normal.colorspace_settings.name = 'Non-Color';
const ta = nt.nodes.new('ShaderNodeTexImage'); ta.image = atlas;
const tn = nt.nodes.new('ShaderNodeTexImage'); tn.image = normal;
nt.nodes.active = ta;
await bpy.ops.object.bake({type: 'EMIT'});
nt.nodes.active = tn;
await bpy.ops.object.bake({type: 'NORMAL', normal_space: 'OBJECT'});
return {atlas: Array.from(atlas.pixels), normal: Array.from(normal.pixels)};
"#;

/// What image.save must leave as it was.
const STATE: &str = r#"
const f = C.scene.render.image_settings;
return [f.file_format, f.color_depth, f.color_mode, f.compression, f.quality,
        ...['Atlas', 'NormalMap'].flatMap((n) => { const i = D.images.get(n);
          return [i.source, i.filepath, i.colorspace_settings.name, i.is_dirty]; })];
"#;

/// Stock: for each file, open ba's .blend, bake as ba did, set the scene's file format to the
/// file's (when it is another) and save_render; then load each EXR, ba's and stock's.
const STOCK_PY: &str = r#"
import bpy, json, sys
blend, out, ba_out, files = sys.argv[sys.argv.index("--") + 1:]
result = {}
for image, name, file_format in json.loads(files):
    bpy.ops.wm.open_mainfile(filepath=blend)
    s = bpy.context.scene
    ob = s.objects["Sphere"]
    bpy.context.view_layer.objects.active = ob
    nt = ob.active_material.node_tree
    tex = {n.image.name: n for n in nt.nodes if n.type == "TEX_IMAGE"}
    nt.nodes.active = tex["Atlas"]
    bpy.ops.object.bake(type="EMIT")
    nt.nodes.active = tex["NormalMap"]
    bpy.ops.object.bake(type="NORMAL", normal_space="OBJECT")
    if s.render.image_settings.file_format != file_format:
        s.render.image_settings.file_format = file_format
    bpy.data.images[image].save_render(out + "/" + name)
    result["atlas"] = list(bpy.data.images["Atlas"].pixels)
    result["normal"] = list(bpy.data.images["NormalMap"].pixels)
for image, name, file_format in json.loads(files):
    if file_format == "OPEN_EXR":
        for side, d in (("stock", out), ("ba", ba_out)):
            result[side + " " + name] = list(bpy.data.images.load(d + "/" + name).pixels)
print("STOCK " + json.dumps(result))
"#;

/// (image, file name, the file format its extension picks)
const FILES: [(&str, &str, &str); 6] = [
    ("Atlas", "atlas.png", "PNG"),
    ("Atlas", "atlas.exr", "OPEN_EXR"),
    ("Atlas", "atlas.jpg", "JPEG"),
    ("Atlas", "atlas.webp", "WEBP"),
    ("Atlas", "atlas.tif", "TIFF"),
    ("NormalMap", "normal.png", "PNG"),
];

fn floats(value: &Value, what: &str) -> Vec<f32> {
    value
        .as_array()
        .unwrap_or_else(|| panic!("{what}: {value}"))
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect()
}

/// A TIFF with its DateTime tag's value ("YYYY:MM:DD HH:MM:SS", the time it was written) blanked.
fn undated(mut tiff: Vec<u8>) -> Vec<u8> {
    let is_date = |w: &[u8]| {
        w.iter().enumerate().all(|(i, &c)| match i {
            4 | 7 | 13 | 16 => c == b':',
            10 => c == b' ',
            _ => c.is_ascii_digit(),
        })
    };
    let at = tiff.windows(19).position(is_date).expect("a TIFF DateTime");
    tiff[at..at + 19].fill(0);
    tiff
}

/// The decoded pixels of a PNG or JPEG, as stored (8 or 16 bits a channel).
fn decoded(path: &Path) -> (image::ColorType, Vec<u8>) {
    let image = image::open(path).unwrap_or_else(|e| panic!("decode {}: {e}", path.display()));
    (image.color(), image.as_bytes().to_vec())
}

#[test]
fn image_save_writes_as_stock_save_render() {
    if crate::support::stock_blender().is_none() { return; }
    let dir = std::env::temp_dir().join(format!("ba_image_save_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let (ba_dir, stock_dir) = (dir.join("ba"), dir.join("stock"));
    std::fs::create_dir_all(&stock_dir).unwrap();
    let blend = dir.join("scene.blend");

    let (blend_at, ba_at) = (blend.clone(), ba_dir.clone());
    let (baked, saved, before, after, refusals, errors) = shared_engine(move |eng| {
        let (blend, ba_dir) = (blend_at, ba_at);
        let handlers = HandlerRegistry::new();
        let specs = SpecRegistry::load_all();
        let mut state = SessionState::new("teartest-image-save");
        let mut cfg = BaConfig {
            gpu: ba_protocol::GpuMode::Off,
            cycles_device: "CPU".into(),
            ..BaConfig::default()
        };
        let mut call = |cmd: &str, params: Value| -> Result<Value, CommandError> {
            handlers.dispatch(cmd, &params, eng, &mut state, &mut cfg, &specs)
        };
        // The program's result, from result_file past 32 KiB.
        let script = |call: &mut dyn FnMut(&str, Value) -> Result<Value, CommandError>,
                      code: &str| {
            let reply = call("script.run", json!({"code": code})).unwrap();
            match reply["result_file"].as_str() {
                Some(file) => serde_json::from_slice(&std::fs::read(file).unwrap()).unwrap(),
                None => reply["result"].clone(),
            }
        };
        call("session.reset", json!({})).unwrap();
        let baked = script(&mut call, SCENE);
        call("session.save", json!({"path": blend, "copy": true})).unwrap();
        let before = script(&mut call, STATE);
        let saved: Vec<Value> = FILES
            .iter()
            .map(|(image, name, _)| {
                call(
                    "image.save",
                    json!({"image": image, "path": ba_dir.join(name)}),
                )
                .unwrap_or_else(|e| panic!("image.save {image} {name}: {e:?}"))
            })
            .collect();
        let after = script(&mut call, STATE);
        let refusals = script(
            &mut call,
            r#"const fail = (f) => { try { f(); return null; } catch (e) { return e.message; } };
               const i = D.images.get('Atlas');
               return [fail(() => i.save()), fail(() => i.save_render('/tmp/ba-x.png'))];"#,
        );
        let errors: Vec<ErrorCode> = [
            json!({"image": "Nope", "path": ba_dir.join("x.png")}),
            json!({"image": "Atlas", "path": ba_dir.join("x.tga")}),
            json!({"image": "Atlas", "path": ba_dir.join("x")}),
            json!({"image": "Atlas", "path": ba_dir}),
        ]
        .into_iter()
        .map(|params| call("image.save", params).unwrap_err().code)
        .collect();
        (baked, saved, before, after, refusals, errors)
    });

    let spec = SpecRegistry::load_all()
        .get("image.save")
        .cloned()
        .expect("image.save");
    let files = json!(FILES).to_string();
    let out = Command::new(support::stock_blender().expect("stock Blender (BA_STOCK_BLENDER)"))
        .env_remove("LD_LIBRARY_PATH")
        .env_remove("DYLD_LIBRARY_PATH")
        .env_remove("DYLD_FALLBACK_LIBRARY_PATH")
        .args([
            "-b",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python-expr",
        ])
        .arg(STOCK_PY)
        .arg("--")
        .args([&blend, &stock_dir, &ba_dir])
        .arg(&files)
        .output()
        .expect("run stock Blender");
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "stock Blender failed: {text}");
    let stock: Value = text
        .lines()
        .find_map(|l| l.strip_prefix("STOCK "))
        .map(|line| serde_json::from_str(line).unwrap())
        .unwrap_or_else(|| panic!("no result from stock Blender: {text}"));

    // The same bake on both sides, HDR colour and normals alike.
    for key in ["atlas", "normal"] {
        let (ba, st) = (floats(&baked[key], key), floats(&stock[key], key));
        assert_eq!(ba.len(), 32 * 32 * 4, "{key}");
        assert!(ba == st, "{key}: ba's bake differs from stock's");
    }
    assert!(
        floats(&baked["atlas"], "atlas").iter().any(|&v| v > 1.0),
        "the atlas is HDR"
    );

    for ((_, name, format), result) in FILES.iter().zip(&saved) {
        let (ba_file, stock_file) = (ba_dir.join(name), stock_dir.join(name));
        let mut ba_bytes = std::fs::read(&ba_file).unwrap();
        let mut stock_bytes = std::fs::read(&stock_file).unwrap();
        assert_eq!(result["format"], *format, "{name}: {result}");
        assert_eq!(result["bytes"], ba_bytes.len(), "{name}: {result}");
        if *format == "TIFF" {
            (ba_bytes, stock_bytes) = (undated(ba_bytes), undated(stock_bytes));
        }
        assert_eq!(
            result["path"],
            ba_file.to_string_lossy().as_ref(),
            "{name}: {result}"
        );
        let errors = validate_params(result, &spec.result_schema);
        assert!(errors.is_empty(), "{name}: {result}: {errors:?}");
        if name.ends_with(".png") || name.ends_with(".jpg") {
            assert!(
                decoded(&ba_file) == decoded(&stock_file),
                "{name}: decoded pixels differ from stock's"
            );
        }
        if *format == "OPEN_EXR" {
            let ba = floats(&stock[format!("ba {name}")], name);
            assert!(
                ba == floats(&stock[format!("stock {name}")], name),
                "{name}: floats differ"
            );
            assert!(
                ba == floats(&baked["atlas"], "atlas"),
                "{name}: not the bake's floats"
            );
        }
        assert!(
            ba_bytes == stock_bytes,
            "{name}: {} bytes, stock's {}: the files differ",
            ba_bytes.len(),
            stock_bytes.len()
        );
    }
    // A colour image gets the view transform, a data one does not: the two PNGs' first pixels
    // are not the bake's floats quantised the same way.
    assert_ne!(
        decoded(&ba_dir.join("atlas.png")).1,
        decoded(&ba_dir.join("normal.png")).1
    );

    assert_eq!(before, after, "image.save changed the scene or an image");
    for message in refusals.as_array().unwrap() {
        let message = message
            .as_str()
            .unwrap_or_else(|| panic!("not refused: {refusals}"));
        assert!(
            message.contains("ba.image.save") && message.contains("image.save command"),
            "{message}"
        );
    }
    assert_eq!(
        errors,
        [
            ErrorCode::NotFound,
            ErrorCode::ValidationError,
            ErrorCode::ValidationError,
            ErrorCode::ValidationError
        ]
    );
    let _ = std::fs::remove_dir_all(&dir);
}
