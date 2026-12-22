//! asset.export's glTF receipt, budget and max_texture_edge, and render.contact_sheet's alpha.
//!
//! - Every .glb/.gltf export reports `gltf`, measured from the written file: drawn triangles and
//!   primitives per mesh instance (two objects sharing one mesh draw it twice), unique triangles,
//!   materials, the sampled images (an alpha base colour and a Non-Color normal map), their
//!   longest side and resident bytes, required extensions and every byte a loader fetches.
//! - A budget it exceeds refuses the export with each violated limit, its actual value and top
//!   contributors, and writes nothing: an existing file keeps its bytes, and no staging
//!   directory, .gltf sidecar or image is left.
//! - max_texture_edge scales the exported textures down, aspect kept, alpha kept, normals unit
//!   length, and the scene's images are unchanged.
//! - A default export is byte for byte what the same native writer writes in place
//!   (bpy.ops.export_scene.gltf), with the same sidecar names: staging changes nothing in the files.
//! - A contact sheet with alpha: true is an RGBA PNG whose cells keep their alpha, from PNG images
//!   and from renders with film_transparent; without it the sheet stays RGB.
//!
//! Cycles CPU at a few pixels.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, CommandError, ErrorCode};
use ba_spec::SpecRegistry;
use crate::support::shared_engine;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

/// BoxA and BoxB share BoxMesh (a cube, 12 triangles, material Paint); TwoTone is a cube with
/// two materials (two primitives); Wire has loose edges only. Paint samples AlphaTex (64x32,
/// alpha 0 on its left half) as base colour and alpha, and NormalTex (32x32, Non-Color) through
/// a normal map.
const SCENE: &str = r#"
const s = C.scene;
for (const o of Array.from(D.objects)) D.objects.remove(o);
const V = [[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]];
const F = [[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]];
const cube = (name) => { const me = D.meshes.new(name); me.from_pydata(V, [], F); me.uv_layers.new(); return me; };
const place = (name, data, x) => { const o = D.objects.new(name, data); s.collection.objects.link(o); o.location = [x, 0, 0]; return o; };
const alpha = D.images.new('AlphaTex', 64, 32, {alpha: true});
const ap = new Float32Array(64 * 32 * 4);
for (let y = 0; y < 32; y++) for (let x = 0; x < 64; x++) {
  const i = (y * 64 + x) * 4; ap[i] = x / 63; ap[i + 1] = y / 31; ap[i + 2] = 0.5; ap[i + 3] = x < 32 ? 0 : 1;
}
alpha.pixels.foreach_set(ap);
const normal = D.images.new('NormalTex', 32, 32);
normal.colorspace_settings.name = 'Non-Color';
const np = new Float32Array(32 * 32 * 4);
for (let i = 0; i < 32 * 32; i++) {
  const t = (i % 32) / 31 - 0.5, z = Math.sqrt(1 - t * t);
  np[i * 4] = t * 0.5 + 0.5; np[i * 4 + 1] = 0.5; np[i * 4 + 2] = z * 0.5 + 0.5; np[i * 4 + 3] = 1;
}
normal.pixels.foreach_set(np);
const paint = D.materials.new('Paint'); paint.use_nodes = true;
const nt = paint.node_tree, bsdf = nt.nodes.get('Principled BSDF');
const ta = nt.nodes.new('ShaderNodeTexImage'); ta.image = alpha;
nt.links.new(ta.outputs['Color'], bsdf.inputs['Base Color']);
nt.links.new(ta.outputs['Alpha'], bsdf.inputs['Alpha']);
const tn = nt.nodes.new('ShaderNodeTexImage'); tn.image = normal;
const nm = nt.nodes.new('ShaderNodeNormalMap');
nt.links.new(tn.outputs['Color'], nm.inputs['Color']);
nt.links.new(nm.outputs['Normal'], bsdf.inputs['Normal']);
const box = cube('BoxMesh'); box.materials.append(paint);
place('BoxA', box, 0); place('BoxB', box, 3);
const two = cube('TwoMesh'); two.materials.append(paint); two.materials.append(D.materials.new('Plain'));
const polys = Array.from(two.polygons); for (let i = 0; i < polys.length; i++) polys[i].material_index = i < 3 ? 0 : 1;
place('TwoTone', two, 6);
const wire = D.meshes.new('WireMesh'); wire.from_pydata([[0,0,0],[1,0,0],[1,1,0]], [[0,1],[1,2]], []);
place('Wire', wire, 9);
return 0;
"#;

/// What max_texture_edge must leave alone: each image's size, pixels and dirty state.
const IMAGES: &str = r#"
return ['AlphaTex', 'NormalTex'].map((n) => { const i = D.images.get(n);
  return [Array.from(i.size), i.is_dirty, Array.from(i.pixels).filter((_, k) => k % 97 == 0)]; });
"#;

/// Texels in a full mip chain down to 1x1.
fn mips(mut w: u64, mut h: u64) -> u64 {
    let mut total = 0;
    loop {
        total += w * h;
        if w == 1 && h == 1 {
            return total;
        }
        (w, h) = ((w / 2).max(1), (h / 2).max(1));
    }
}

/// A GLB's JSON and binary chunk.
fn glb(path: &Path) -> (Value, Vec<u8>) {
    let bytes = std::fs::read(path).unwrap();
    assert_eq!(&bytes[..4], b"glTF", "{}", path.display());
    let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
    let json_len = word(12);
    let json = serde_json::from_slice(&bytes[20..20 + json_len]).unwrap();
    let bin_at = 20 + json_len;
    let bin = bytes[bin_at + 8..bin_at + 8 + word(bin_at)].to_vec();
    (json, bin)
}

/// The decoded image `name` of a GLB, from its bufferView.
fn glb_image(path: &Path, name: &str) -> image::RgbaImage {
    let (json, bin) = glb(path);
    let image = json["images"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["name"] == name)
        .unwrap_or_else(|| panic!("no image {name}: {json}"));
    let view = &json["bufferViews"][image["bufferView"].as_u64().unwrap() as usize];
    let at = view["byteOffset"].as_u64().unwrap_or(0) as usize;
    let len = view["byteLength"].as_u64().unwrap() as usize;
    image::load_from_memory(&bin[at..at + len])
        .unwrap()
        .to_rgba8()
}

/// Every entry of a directory, by name.
fn entries(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

/// One command call in the session.
type Call<'a> = Box<dyn FnMut(&str, Value) -> Result<Value, CommandError> + 'a>;

struct Session<'a> {
    call: Call<'a>,
}

impl Session<'_> {
    fn ok(&mut self, cmd: &str, params: Value) -> Value {
        (self.call)(cmd, params.clone()).unwrap_or_else(|e| panic!("{cmd} {params}: {e:?}"))
    }
    fn err(&mut self, cmd: &str, params: Value) -> CommandError {
        match (self.call)(cmd, params.clone()) {
            Ok(v) => panic!("{cmd} {params} succeeded: {v}"),
            Err(e) => e,
        }
    }
    fn script(&mut self, code: &str) -> Value {
        self.ok("script.run", json!({"code": code}))["result"].clone()
    }
}

fn with_session(tag: &str, test: impl FnOnce(&mut Session, &Path) + Send + 'static) {
    let dir = std::env::temp_dir().join(format!("ba_web_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let at = dir.clone();
    let session = format!("teartest-web-{tag}");
    shared_engine(move |eng| {
        let handlers = HandlerRegistry::new();
        let specs = SpecRegistry::load_all();
        let mut state = SessionState::new(&session);
        let mut cfg = BaConfig {
            gpu: ba_protocol::GpuMode::Off,
            cycles_device: "CPU".into(),
            ..BaConfig::default()
        };
        let mut s = Session {
            call: Box::new(move |cmd, params| {
                handlers.dispatch(cmd, &params, eng, &mut state, &mut cfg, &specs)
            }),
        };
        s.ok("session.reset", json!({"width": 16, "height": 16}));
        test(&mut s, &at);
    });
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_gltf_export_reports_what_it_wrote() {
    with_session("receipt", |s, dir| {
        s.script(SCENE);
        let expected = |total: u64| {
            json!({
                // BoxMesh twice (BoxA, BoxB) and TwoMesh once; Wire's loose edges draw nothing.
                "triangles": 12 * 2 + 12, "unique_triangles": 12 + 12,
                "primitives": 2 + 2, "materials": 2,
                "textures": 2, "max_texture_edge": 64,
                "texture_bytes": mips(64, 32) * 4 + mips(32, 32) * 4,
                "extensions_required": [], "total_bytes": total,
            })
        };
        let path = dir.join("scene.glb");
        let out = s.ok("asset.export", json!({"path": path}));
        let len = std::fs::metadata(&path).unwrap().len();
        assert_eq!(out["gltf"], expected(len), "{out}");
        assert_eq!(out["bytes"], len);
        // A .gltf counts its JSON and every file it references.
        let path = dir.join("sep").join("scene.gltf");
        let out = s.ok("asset.export", json!({"path": path}));
        let total: u64 = entries(&dir.join("sep"))
            .iter()
            .map(|n| std::fs::metadata(dir.join("sep").join(n)).unwrap().len())
            .sum();
        assert_eq!(
            out["gltf"],
            expected(total),
            "{out} {:?}",
            entries(&dir.join("sep"))
        );
        assert_eq!(out["bytes"], std::fs::metadata(&path).unwrap().len());
        // Other formats have no receipt.
        let out = s.ok("asset.export", json!({"path": dir.join("scene.obj")}));
        assert!(out.get("gltf").is_none(), "{out}");
    });
}

#[test]
fn an_export_over_budget_writes_nothing() {
    with_session("budget", |s, dir| {
        s.script(SCENE);
        let path = dir.join("scene.glb");
        std::fs::write(&path, b"previous export").unwrap();
        let error = s.err(
            "asset.export",
            json!({"path": path, "budget": {"triangles": 30, "materials": 2, "max_texture_edge": 40}}),
        );
        assert_eq!(error.code, ErrorCode::ValidationError, "{error:?}");
        assert!(
            error.message.contains("triangles 36 > 30")
                && error.message.contains("max_texture_edge 64 > 40"),
            "{error:?}"
        );
        let details = error.details.clone().unwrap();
        assert_eq!(
            details["violations"],
            json!([
                {"limit": "triangles", "max": 30, "actual": 36,
                 "top": [{"name": "BoxMesh", "value": 24}, {"name": "TwoMesh", "value": 12}]},
                {"limit": "max_texture_edge", "max": 40, "actual": 64,
                 "top": [{"name": "AlphaTex", "value": 64}, {"name": "NormalTex", "value": 32}]},
            ]),
            "{details}"
        );
        assert_eq!(details["gltf"]["triangles"], 36, "{details}");
        assert_eq!(std::fs::read(&path).unwrap(), b"previous export");
        assert_eq!(entries(dir), ["scene.glb"]);
        // A .gltf refusal leaves no sidecar either.
        let sep = dir.join("sep");
        std::fs::create_dir_all(&sep).unwrap();
        let error = s.err(
            "asset.export",
            json!({"path": sep.join("scene.gltf"), "budget": {"texture_bytes": 1000}}),
        );
        assert_eq!(error.code, ErrorCode::ValidationError, "{error:?}");
        assert!(entries(&sep).is_empty(), "{:?}", entries(&sep));
        // Within budget it is published, and the staging directory is gone.
        let out = s.ok(
            "asset.export",
            json!({"path": path, "budget": {"triangles": 36, "textures": 2, "total_bytes": 10_000_000}}),
        );
        assert_eq!(out["gltf"]["triangles"], 36);
        assert_ne!(std::fs::read(&path).unwrap(), b"previous export");
        assert_eq!(entries(dir), ["scene.glb", "sep"]);
        // A limit must be a positive integer.
        let error = s.err(
            "asset.export",
            json!({"path": path, "budget": {"triangles": 0}}),
        );
        assert_eq!(error.code, ErrorCode::ValidationError, "{error:?}");
        // Only glTF takes a budget.
        let error = s.err(
            "asset.export",
            json!({"path": dir.join("x.obj"), "budget": {"triangles": 1}}),
        );
        assert_eq!(error.code, ErrorCode::ValidationError, "{error:?}");
    });
}

#[test]
fn max_texture_edge_scales_exported_textures_and_leaves_the_scene_images() {
    with_session("cap", |s, dir| {
        s.script(SCENE);
        let before = s.script(IMAGES);
        let path = dir.join("capped.glb");
        let out = s.ok(
            "asset.export",
            json!({"path": path, "max_texture_edge": 16}),
        );
        assert_eq!(out["gltf"]["max_texture_edge"], 16, "{out}");
        assert_eq!(
            out["gltf"]["texture_bytes"],
            mips(16, 8) * 4 + mips(16, 16) * 4,
            "{out}"
        );
        assert_eq!(out["bytes"], std::fs::metadata(&path).unwrap().len());
        assert_eq!(s.script(IMAGES), before, "the scene's images changed");
        // Aspect kept; the transparent half stays transparent, the opaque half opaque.
        let colour = glb_image(&path, "AlphaTex");
        assert_eq!(colour.dimensions(), (16, 8));
        assert_eq!(colour.get_pixel(0, 4)[3], 0);
        assert_eq!(colour.get_pixel(15, 4)[3], 255);
        // Normals stay unit vectors.
        let normals = glb_image(&path, "NormalTex");
        assert_eq!(normals.dimensions(), (16, 16));
        for px in normals.pixels() {
            let v: Vec<f64> = px.0[..3]
                .iter()
                .map(|&c| c as f64 / 255.0 * 2.0 - 1.0)
                .collect();
            let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            assert!((len - 1.0).abs() < 0.02, "{px:?}: length {len}");
        }
        // The rest of the file is intact: the same meshes and counts as without the cap.
        assert_eq!(out["gltf"]["triangles"], 36);
        // A .gltf's image files are rewritten in its staging directory.
        let sep = dir.join("sep");
        let out = s.ok(
            "asset.export",
            json!({"path": sep.join("capped.gltf"), "max_texture_edge": 20}),
        );
        assert_eq!(out["gltf"]["max_texture_edge"], 20, "{out}");
        let (gltf, _): (Value, ()) = (
            serde_json::from_slice(&std::fs::read(sep.join("capped.gltf")).unwrap()).unwrap(),
            (),
        );
        for image in gltf["images"].as_array().unwrap() {
            let file = sep.join(image["uri"].as_str().unwrap());
            let (w, h) = image::image_dimensions(&file).unwrap();
            assert_eq!(w.max(h), 20, "{}", file.display());
        }
        assert_eq!(s.script(IMAGES), before, "the scene's images changed");
        let error = s.err(
            "asset.export",
            json!({"path": dir.join("x.usdc"), "max_texture_edge": 16}),
        );
        assert_eq!(error.code, ErrorCode::ValidationError, "{error:?}");
    });
}

/// The same native writer exporting in place, through bpy.ops.export_scene.gltf in a script (no
/// staging directory): what asset.export asks of it for a default export.
const IN_PLACE: &str = r#"
const options = {use_selection: false, export_apply: true, export_cameras: true,
                 export_lights: true, export_tangents: true};
await bpy.ops.export_scene.gltf({...options, filepath: params.dir + '/scene.glb', export_format: 'GLB'});
await bpy.ops.export_scene.gltf({...options, filepath: params.dir + '/sep/scene.gltf', export_format: 'GLTF_SEPARATE'});
return 0;
"#;

#[test]
fn a_default_export_is_byte_for_byte_the_writers_in_place() {
    with_session("identical", |s, dir| {
        s.script(SCENE);
        let (staged, direct) = (dir.join("staged"), dir.join("direct"));
        std::fs::create_dir_all(direct.join("sep")).unwrap();
        s.ok("asset.export", json!({"path": staged.join("scene.glb")}));
        s.ok(
            "asset.export",
            json!({"path": staged.join("sep").join("scene.gltf")}),
        );
        s.ok(
            "script.run",
            json!({"code": IN_PLACE, "params": {"dir": direct}}),
        );
        for sub in ["", "sep"] {
            let (ours, theirs) = (staged.join(sub), direct.join(sub));
            assert_eq!(entries(&ours), entries(&theirs), "file names in '{sub}'");
            for name in entries(&ours) {
                if ours.join(&name).is_file() {
                    assert!(
                        std::fs::read(ours.join(&name)).unwrap()
                            == std::fs::read(theirs.join(&name)).unwrap(),
                        "{sub}/{name} differs from the writer's in-place export"
                    );
                }
            }
        }
        assert_eq!(entries(&staged), ["scene.glb", "sep"]);
        assert!(
            entries(&staged.join("sep")).len() >= 2,
            "{:?}",
            entries(&staged)
        );
    });
}

/// A 16x16 RGBA PNG whose alpha is x * 16 + y for a seed-shifted pattern.
fn rgba_png(path: &Path, seed: u8) -> image::RgbaImage {
    let img = image::RgbaImage::from_fn(16, 16, |x, y| {
        image::Rgba([
            seed,
            x as u8 * 16,
            y as u8 * 16,
            (x as u8 * 16 + y as u8).wrapping_add(seed),
        ])
    });
    img.save(path).unwrap();
    img
}

#[test]
fn an_alpha_sheet_keeps_each_cells_alpha() {
    with_session("sheet", |s, dir| {
        let (a, b) = (dir.join("a.png"), dir.join("b.png"));
        let (ia, ib) = (rgba_png(&a, 3), rgba_png(&b, 101));
        let sheet = |alpha: bool| {
            json!({"images": [a, b], "cols": 2, "tile_width": 16, "tile_height": 16, "gutter": 0,
                   "label_position": "none", "alpha": alpha, "path": dir.join(format!("sheet_{alpha}.png"))})
        };
        let out = s.ok("render.contact_sheet", sheet(true));
        let png = image::open(out["path"].as_str().unwrap()).unwrap();
        assert_eq!(png.color(), image::ColorType::Rgba8);
        let png = png.to_rgba8();
        assert_eq!(png.dimensions(), (32, 16));
        for (cell, source) in [(0u32, &ia), (16, &ib)] {
            for (x, y, px) in source.enumerate_pixels() {
                assert_eq!(
                    png.get_pixel(cell + x, y)[3],
                    px[3],
                    "cell at {cell}: ({x}, {y})"
                );
            }
        }
        assert!(Path::new(&format!("{}", dir.join("sheet_true.cells.json").display())).exists());
        // Without alpha the sheet is RGB, as before.
        let out = s.ok("render.contact_sheet", sheet(false));
        assert_eq!(
            image::open(out["path"].as_str().unwrap()).unwrap().color(),
            image::ColorType::Rgb8
        );

        // Rendered tiles with film_transparent: the empty corners are transparent, the plane is
        // opaque, and the gutter between them is transparent.
        s.script(
            r#"const s = C.scene;
               for (const o of Array.from(D.objects)) if (o.type != 'CAMERA') D.objects.remove(o);
               s.render.engine = 'CYCLES'; s.cycles.samples = 1; s.cycles.device = 'CPU';
               s.render.film_transparent = true; s.render.image_settings.color_mode = 'RGBA';
               const me = D.meshes.new('Card');
               me.from_pydata([[-0.4,-0.4,0],[0.4,-0.4,0],[0.4,0.4,0],[-0.4,0.4,0]], [], [[0,1,2,3]]);
               s.collection.objects.link(D.objects.new('Card', me));
               let cam = s.camera;
               if (!cam) { cam = D.objects.new('Cam', D.cameras.new('Cam')); s.collection.objects.link(cam); s.camera = cam; }
               cam.location = [0, 0, 3]; cam.rotation_euler = [0, 0, 0];
               cam.data.type = 'ORTHO'; cam.data.ortho_scale = 2;
               return 0;"#,
        );
        let out = s.ok(
            "render.contact_sheet",
            json!({"frames": [1, 2], "cols": 2, "tile_width": 32, "tile_height": 32, "gutter": 2,
                   "label_position": "none", "alpha": true, "path": dir.join("rendered.png")}),
        );
        let png = image::open(out["path"].as_str().unwrap())
            .unwrap()
            .to_rgba8();
        assert_eq!(png.dimensions(), (2 + 32 + 2 + 32 + 2, 2 + 32 + 2));
        for cell in [2u32, 36] {
            assert_eq!(
                png.get_pixel(cell + 1, 3)[3],
                0,
                "corner of the cell at {cell}"
            );
            assert_eq!(
                png.get_pixel(cell + 16, 18)[3],
                255,
                "centre of the cell at {cell}"
            );
        }
        assert_eq!(png.get_pixel(35, 18)[3], 0, "gutter");
    });
}

/// Every file and directory under `dir`, by relative path, with each file's bytes.
fn snapshot(dir: &Path) -> std::collections::BTreeMap<PathBuf, Option<Vec<u8>>> {
    let mut out = std::collections::BTreeMap::new();
    let mut stack = vec![PathBuf::new()];
    while let Some(rel) = stack.pop() {
        for entry in std::fs::read_dir(dir.join(&rel)).unwrap() {
            let entry = entry.unwrap();
            let rel = rel.join(entry.file_name());
            if entry.file_type().unwrap().is_dir() {
                out.insert(rel.clone(), None);
                stack.push(rel);
            } else {
                out.insert(rel.clone(), Some(std::fs::read(dir.join(&rel)).unwrap()));
            }
        }
    }
    out
}

#[test]
fn a_gltf_publish_that_cannot_finish_leaves_the_previous_export() {
    with_session("probe", |s, dir| {
        s.script(SCENE);
        // Its sidecar sorts after scene.bin, so a publication reaches it after the .bin.
        s.script("D.images.get('AlphaTex').name = 'tex'; return 0;");
        let sep = dir.join("sep");
        s.ok("asset.export", json!({"path": sep.join("scene.gltf")}));
        // A directory where the next export writes tex.png.
        std::fs::remove_file(sep.join("tex.png")).unwrap();
        std::fs::create_dir_all(sep.join("tex.png").join("inside")).unwrap();
        let before = snapshot(&sep);
        // Another export (one object: another .gltf and .bin) cannot put tex.png in place.
        let error = s.err(
            "asset.export",
            json!({"path": sep.join("scene.gltf"), "objects": ["TwoTone"]}),
        );
        assert_eq!(error.code, ErrorCode::BlenderError, "{error:?}");
        assert!(error.message.contains("tex.png"), "{error:?}");
        assert!(
            snapshot(&sep) == before,
            "the previous export changed: {:?}",
            entries(&sep)
        );
        assert_eq!(
            entries(&sep),
            ["NormalTex.png", "scene.bin", "scene.gltf", "tex.png"]
        );
        assert_eq!(entries(dir), ["sep"]);
    });
}

#[cfg(unix)]
#[test]
fn an_export_writes_through_a_link_chain_and_refuses_a_dangling_link() {
    with_session("links", |s, dir| {
        s.script(SCENE);
        let real = dir.join("real.glb");
        std::fs::write(&real, b"old").unwrap();
        std::os::unix::fs::symlink("real.glb", dir.join("b.glb")).unwrap();
        std::os::unix::fs::symlink("b.glb", dir.join("a.glb")).unwrap();
        s.ok("asset.export", json!({"path": dir.join("a.glb")}));
        assert_eq!(&std::fs::read(&real).unwrap()[..4], b"glTF");
        for link in ["a.glb", "b.glb"] {
            let meta = std::fs::symlink_metadata(dir.join(link)).unwrap();
            assert!(meta.file_type().is_symlink(), "{link} is no longer a link");
        }
        // A link to nothing is refused, and nothing is made where it points.
        std::os::unix::fs::symlink("missing/target.glb", dir.join("dangling.glb")).unwrap();
        let error = s.err("asset.export", json!({"path": dir.join("dangling.glb")}));
        assert_eq!(error.code, ErrorCode::BlenderError, "{error:?}");
        assert!(!dir.join("missing").exists());
        assert_eq!(entries(dir), ["a.glb", "b.glb", "dangling.glb", "real.glb"]);
    });
}

#[test]
fn qa_counts_instances_joins_seams_and_publishes_once() {
    with_session("qa", |s, dir| {
        s.script(SCENE);
        let path = dir.join("review.glb");
        let qa = s.ok("export.glb", json!({"path":path}));
        // Two instances, one two-material mesh, and a line-only object.
        assert_eq!(qa["objects"], 3, "{qa}");
        assert_eq!(qa["triangles"], 36);
        assert_eq!(qa["non_manifold_edges"], 0);
        assert_eq!(qa["degenerate_tris"], 0);
        assert_eq!(
            qa["bounds_yup"],
            json!({"min":[-1.,-1.,-1.],"max":[7.,1.,1.],"size":[8.,2.,2.]})
        );
        let before = snapshot(dir);
        // No triangle mesh: fail only after reading back the staged export.
        s.err("export.glb", json!({"path":path,"objects":["Wire"]}));
        assert_eq!(snapshot(dir), before);
        let hard = dir.join("review-hardlink.glb");
        std::fs::hard_link(&path, &hard).unwrap();
        let error = s.err("export.glb", json!({"path":path,"objects":["BoxA"]}));
        std::fs::remove_file(&hard).unwrap();
        assert!(error.message.contains("hard link"), "{error:?}");
        assert_eq!(snapshot(dir), before);
    });
}
