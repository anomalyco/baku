//! Empirical Cycles coverage for generic mesh attributes staged as BAATTR01
//! across shape keys, subdivision, modifier stacks, and the Wave modifier.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, CommandError, GpuMode};
use ba_spec::SpecRegistry;
use crate::support::{in_fresh_process, shared_engine};

fn ensure_cycles_worker() -> bool {
    if let Ok(found) = ba_core::cycles_live::discover_worker(&[])
        && found.is_file()
    {
        return true;
    }
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let cwd = std::env::current_dir().unwrap_or_default();
    let relative = std::path::Path::new("build/ba-cycles-worker/package/ba-cycles-worker");
    for root in [manifest, cwd.as_path()] {
        for ancestor in root.ancestors() {
            let candidate = ancestor.join(relative);
            if candidate.is_file() {
                // SAFETY: called in a fresh isolated test process before threads start.
                unsafe {
                    std::env::set_var("BA_CYCLES_WORKER", &candidate);
                }
                return true;
            }
        }
    }
    false
}
use serde_json::{Value, json};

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
            cfg: BaConfig {
                gpu: GpuMode::Off,
                cycles_device: "CPU".into(),
                ..BaConfig::default()
            },
        };
        session.ok("session.reset", json!({"width": 64, "height": 64}));
        session
    }

    fn call(&mut self, cmd: &str, params: Value) -> Result<Value, CommandError> {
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
            .unwrap_or_else(|error| panic!("{cmd} {params} failed: {error:?}"))
    }

    fn script(&mut self, code: &str) -> Value {
        self.ok("script.run", json!({"code": code, "detail": true}))["result"].clone()
    }

    fn open(&mut self, path: &std::path::Path) {
        self.ok("session.open", json!({"path": path.to_string_lossy()}));
    }

    fn save(&mut self, path: &std::path::Path) {
        self.ok("session.save", json!({"path": path.to_string_lossy()}));
    }

    fn render(&mut self, path: &std::path::Path) -> Option<image::RgbImage> {
        if !ensure_cycles_worker() {
            return None;
        }
        self.ok(
            "render.frame",
            json!({"path": path.to_string_lossy(), "width": 64, "height": 64}),
        );
        Some(
            image::open(path)
                .unwrap_or_else(|error| panic!("open {}: {error}", path.display()))
                .to_rgb8(),
        )
    }
}

#[derive(Debug)]
struct AttributeSlab {
    owner: String,
    label: String,
    corners: bool,
    position_hash: [u8; 32],
    values: Vec<[f32; 4]>,
}

fn attribute_slabs(eng: &crate::support::NativeEngine) -> Vec<AttributeSlab> {
    let snapshot = eng.evaluate_current().expect("evaluate snapshot");
    let mut out = Vec::new();
    let entity_names: std::collections::HashMap<ba_scene_graph::Id, String> =
        ba_core::scene::entities(&snapshot)
            .filter_map(|e| {
                let raw = snapshot.bytes(e.name)?;
                let name = std::str::from_utf8(raw.get(8..)?).ok()?.to_owned();
                Some((e.id, name))
            })
            .collect();
    for slab in snapshot.slabs() {
        let bytes = slab.bytes();
        let is_v1 = bytes.starts_with(b"BAATTR01");
        let is_v2 = bytes.starts_with(b"BAATTR02");
        if (!is_v1 && !is_v2) || bytes.len() < 8 + 32 + 32 + 8 {
            continue;
        }
        let mut at = 8usize;
        let position_hash: [u8; 32] = bytes[at..at + 32].try_into().unwrap();
        at += 64;
        let read_text = |at: &mut usize| -> Option<String> {
            let len = u32::from_le_bytes(bytes.get(*at..*at + 4)?.try_into().ok()?) as usize;
            *at += 4;
            let text = std::str::from_utf8(bytes.get(*at..*at + len)?).ok()?;
            *at += len;
            Some(text.to_owned())
        };
        let owner = if is_v2 {
            let Some(id_bytes) = bytes.get(at..at + 16) else { continue };
            at += 16;
            let id: ba_scene_graph::Id = id_bytes.try_into().unwrap();
            entity_names.get(&id).cloned().unwrap_or_default()
        } else {
            let Some(owner) = read_text(&mut at) else { continue };
            owner
        };
        let Some(label) = read_text(&mut at) else { continue };
        let Some(&corners) = bytes.get(at) else { continue };
        at += 1;
        let rest = &bytes[at..];
        if !rest.len().is_multiple_of(16) {
            continue;
        }
        let values = rest
            .as_chunks::<16>()
            .0
            .iter()
            .map(|chunk| {
                std::array::from_fn(|k| {
                    f32::from_le_bytes(chunk[k * 4..k * 4 + 4].try_into().unwrap())
                })
            })
            .collect();
        out.push(AttributeSlab {
            owner,
            label,
            corners: corners != 0,
            position_hash,
            values,
        });
    }
    out
}

fn base_scene_material(name: &str) -> String {
    format!(
        r#"
const sc=C.scene;
for (const o of [...D.objects]) D.objects.remove(o, {{do_unlink:true}});
if (!sc.world) sc.world = D.worlds.new('World');
sc.world.use_nodes = true;
const bg = sc.world.node_tree.nodes.get('Background');
if (bg) bg.inputs.get('Strength').default_value = 0;
const mat = D.materials.new('AttrMat');
mat.use_nodes = true;
const nt = mat.node_tree;
nt.nodes.clear();
const attr = nt.nodes.new('ShaderNodeAttribute');
attr.attribute_name = '{name}';
const emission = nt.nodes.new('ShaderNodeEmission');
const output = nt.nodes.new('ShaderNodeOutputMaterial');
nt.links.new(attr.outputs.get('Color'), emission.inputs.get('Color'));
nt.links.new(emission.outputs.get(0), output.inputs.get(0));
sc.render.engine = 'CYCLES';
sc.cycles.use_denoising = false;
sc.cycles.samples = 1;
sc.cycles.seed = 1;
sc.render.dither_intensity = 0;
sc.view_settings.view_transform = 'Standard';
sc.frame_set(1);
"#
    )
}

#[test]
fn active_shape_key_attribute_is_staged_and_rendered() {
    if !in_fresh_process() {
        return;
    }
    let _ = ensure_cycles_worker();
    shared_engine(|eng| {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("shape.blend");
        let png = dir.path().join("shape.png");
        let mut session = Session::new(eng, "mm-r2-shape-key");
        let script = format!(
            r#"
{}
const me = D.meshes.new('ShapeMe');
me.from_pydata(
    [[-0.25,-0.25,0],[0.25,-0.25,0],[0.25,0.25,0],[-0.25,0.25,0]],
    [],
    [[0,1,2,3]]
);
const shade = me.attributes.new('shade', 'FLOAT', 'POINT');
shade.data.foreach_set('value', new Float32Array([1,1,1,1]));
const ob = D.objects.new('ShapeObject', me);
sc.collection.objects.link(ob);
ob.data.materials.append(D.materials.get('AttrMat'));
ob.shape_key_add({{name:'Basis', from_mix:false}});
const key = ob.shape_key_add({{name:'Wide', from_mix:false}});
for (const point of key.data) point.co = [point.co[0] * 4, point.co[1] * 4, point.co[2]];
key.value = 1.0;
const cam = D.objects.new('Cam', D.cameras.new('Cam'));
sc.collection.objects.link(cam);
cam.data.type = 'ORTHO';
cam.data.ortho_scale = 4;
cam.location = [0, 0, 5];
sc.camera = cam;
return null;
"#,
            base_scene_material("shade")
        );
        session.script(&script);
        session.save(&path);
        session.open(&path);
        let slabs = attribute_slabs(session.eng);
        let slab = slabs
            .iter()
            .find(|slab| slab.label == ".cycles.attr.shade")
            .expect("shape-keyed attribute BAATTR01");
        assert_eq!(slab.owner, "ShapeObject");
        assert!(!slab.corners);
        assert_eq!(slab.values.len(), 4);
        assert!(slab.values.iter().all(|value| (value[0] - 1.0).abs() < 1e-6));
        if let Some(image) = session.render(&png) {
            let center = image.get_pixel(32, 32).0;
            assert!(center[0] > 200 && center[1] > 200 && center[2] > 200, "{center:?}");
            // The active shape key scaled the quad by four; these pixels are
            // outside the basis quad and only visible when the key is evaluated.
            let outer = image.get_pixel(44, 32).0;
            assert!(outer[0] > 200, "{outer:?}");
            let outside = image.get_pixel(8, 32).0;
            assert!(outside[0] < 30, "{outside:?}");
        }
    });
}

#[test]
fn subsurf_cpu_interpolates_point_attributes_at_levels_one_and_two() {
    if !in_fresh_process() {
        return;
    }
    let _ = ensure_cycles_worker();
    shared_engine(|eng| {
        let dir = tempfile::tempdir().unwrap();
        for levels in [1u32, 2] {
            let path = dir.path().join(format!("sub{levels}.blend"));
            let png = dir.path().join(format!("sub{levels}.png"));
            let mut session = Session::new(eng, &format!("mm-r2-sub-{levels}"));
            let script = format!(
                r#"
{}
const me = D.meshes.new('SubMe');
me.from_pydata(
    [[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]],
    [],
    [[0,1,2,3]]
);
const shade = me.attributes.new('shade', 'FLOAT', 'POINT');
shade.data.foreach_set('value', new Float32Array([0,1,1,0]));
const ob = D.objects.new('SubObject', me);
sc.collection.objects.link(ob);
ob.data.materials.append(D.materials.get('AttrMat'));
const sub = ob.modifiers.new('Sub', 'SUBSURF');
sub.subdivision_type = 'CATMULL_CLARK';
sub.levels = {levels};
sub.render_levels = {levels};
const cam = D.objects.new('Cam', D.cameras.new('Cam'));
sc.collection.objects.link(cam);
cam.data.type = 'ORTHO';
cam.data.ortho_scale = 4;
cam.location = [0, 0, 5];
sc.camera = cam;
"#,
                base_scene_material("shade")
            );
            session.script(&script);
            session.save(&path);
            session.open(&path);
            let slabs = attribute_slabs(session.eng);
            let slab = slabs
                .iter()
                .find(|slab| slab.label == ".cycles.attr.shade")
                .expect("subdivision point attribute");
            assert!(!slab.corners);
            assert!(slab.values.len() > 4, "levels={levels}");
            assert!(slab.values.iter().all(|value| value[0].is_finite()));
            assert!(
                slab.values
                    .iter()
                    .any(|value| (value[0] - 0.5).abs() < 1e-5),
                "levels={levels}: {:?}",
                slab.values
            );
            if levels == 2 {
                assert!(
                    slab.values
                        .iter()
                        .any(|value| (value[0] - 0.25).abs() < 1e-5)
                        && slab.values
                            .iter()
                            .any(|value| (value[0] - 0.75).abs() < 1e-5)
                );
            }
            if let Some(image) = session.render(&png) {
                let center = image.get_pixel(32, 32).0;
                assert!(
                    (165..=210).contains(&center[0]),
                    "levels={levels}: center {center:?}"
                );
            }
        }
    });
}

#[test]
fn modifier_stack_interpolates_point_corner_and_face_attributes() {
    if !in_fresh_process() {
        return;
    }
    let _ = ensure_cycles_worker();
    shared_engine(|eng| {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("stack.blend");
        let png = dir.path().join("stack.png");
        let mut session = Session::new(eng, "mm-r2-stack");
        let script = format!(
            r#"
{}
const grid = (name, x, domain, type, values) => {{
    const me = D.meshes.new(name + 'Me');
    const verts = [];
    for (let y = -1; y <= 1; y++) for (let j = -1; j <= 1; j++) verts.push([j, y, 0]);
    me.from_pydata(verts, [], [[0,1,4,3],[1,2,5,4],[3,4,7,6],[4,5,8,7]]);
    const attr = me.attributes.new('shade', type, domain);
    if (type === 'FLOAT') attr.data.foreach_set('value', new Float32Array(values));
    else attr.data.foreach_set('color', new Float32Array(values));
    const ob = D.objects.new(name, me);
    sc.collection.objects.link(ob);
    ob.location.x = x;
    ob.data.materials.append(matFor(name));
    const sub = ob.modifiers.new('Sub', 'SUBSURF');
    sub.subdivision_type = 'CATMULL_CLARK';
    sub.levels = 1;
    sub.render_levels = 1;
    const solid = ob.modifiers.new('Solid', 'SOLIDIFY');
    solid.thickness = 0.05;
    solid.offset = 1.0;
    solid.use_rim = true;
}};
const matFor = (name) => {{
    const mat = D.materials.new('Mat_' + name);
    mat.use_nodes = true;
    const nt = mat.node_tree;
    nt.nodes.clear();
    const attr = nt.nodes.new('ShaderNodeAttribute');
    attr.attribute_name = 'shade';
    const emission = nt.nodes.new('ShaderNodeEmission');
    const output = nt.nodes.new('ShaderNodeOutputMaterial');
    nt.links.new(attr.outputs.get('Color'), emission.inputs.get('Color'));
    nt.links.new(emission.outputs.get(0), output.inputs.get(0));
    return mat;
}};
grid('PointObj', -3, 'POINT', 'FLOAT', [0.25,0.5,0.75,0.25,0.5,0.75,0.25,0.5,0.75]);
grid('CornerObj', 0, 'CORNER', 'FLOAT', [0,1,0,1, 1,0,1,0, 0,1,0,1, 1,0,1,0]);
grid('FaceObj', 3, 'FACE', 'FLOAT', [0.2,0.6,0.4,0.8]);
const cam = D.objects.new('Cam', D.cameras.new('Cam'));
sc.collection.objects.link(cam);
cam.data.type = 'ORTHO';
cam.data.ortho_scale = 12;
cam.location = [0, 0, 6];
sc.camera = cam;
"#,
            base_scene_material("shade")
        );
        session.script(&script);
        session.save(&path);
        session.open(&path);
        let slabs = attribute_slabs(session.eng);
        for (owner, corners) in [("PointObj", false), ("CornerObj", true), ("FaceObj", true)] {
            let slab = slabs
                .iter()
                .find(|slab| slab.owner == owner && slab.label == ".cycles.attr.shade")
                .unwrap_or_else(|| panic!("missing BAATTR01 slab for {owner}: {slabs:?}"));
            assert_eq!(slab.corners, corners, "{owner}");
            assert!(!slab.values.is_empty(), "{owner}");
            assert!(
                slab.values
                    .iter()
                    .flatten()
                    .all(|value| value.is_finite()),
                "{owner}"
            );
            if owner != "FaceObj" {
                assert!(
                    slab.values
                        .iter()
                        .any(|value| value[0] > 0.05 && value[0] < 0.95),
                    "{owner}: {:?}",
                    slab.values
                );
            } else {
                assert!(slab.values.len().is_multiple_of(3));
                assert!(slab.values.iter().any(|value| (value[0] - 0.8).abs() < 1e-5));
            }
        }
        if let Some(image) = session.render(&png) {
            for (x, label) in [(16u32, "PointObj"), (32, "CornerObj"), (48, "FaceObj")] {
                let pixel = image.get_pixel(x, 32).0;
                assert!(pixel.iter().any(|channel| *channel > 10), "{label}: {pixel:?}");
            }
        }
    });
}

fn patch_wave(bytes: &[u8], flag: i16, floats: &[(&str, f32)]) -> Vec<u8> {
    let mut blend = ba_blend::Blend::parse(bytes).expect("parse Wave blend");
    type WaveBlockPatch = (u64, Vec<(String, usize)>, Option<usize>);
    let blocks: Vec<WaveBlockPatch> = blend
        .blocks()
        .iter()
        .filter(|block| {
            blend
                .dna()
                .structure(block.sdna)
                .is_some_and(|structure| structure.name == "WaveModifierData")
        })
        .map(|block| {
            let value = blend.get(block.old).expect("wave block value");
            let fields = floats
                .iter()
                .map(|&(name, _)| {
                    (
                        name.to_owned(),
                        value.field(name).expect("wave field").offset(),
                    )
                })
                .collect();
            let flag_offset = value.field("flag").expect("wave flag").offset();
            (block.old, fields, Some(flag_offset))
        })
        .collect();
    assert!(!blocks.is_empty(), "WaveModifierData block missing");
    let endian = blend.header().endian;
    for (old, fields, flag_offset) in blocks {
        for ((_, value), (_, offset)) in floats.iter().zip(fields) {
            blend.patch_f32(old, offset, &[*value]).unwrap();
        }
        let flag_bytes = match endian {
            ba_blend::Endian::Little => flag.to_le_bytes(),
            ba_blend::Endian::Big => flag.to_be_bytes(),
        };
        let payload = blend.data_mut(old).unwrap();
        let at = flag_offset.expect("flag offset");
        payload[at..at + 2].copy_from_slice(&flag_bytes);
    }
    blend.as_bytes().to_vec()
}

#[test]
fn wave_modifier_deforms_geometry_and_preserves_staged_attributes() {
    if !in_fresh_process() {
        return;
    }
    let _ = ensure_cycles_worker();
    shared_engine(|eng| {
        let dir = tempfile::tempdir().unwrap();
        let raw = dir.path().join("wave_raw.blend");
        let control_path = dir.path().join("wave_control.blend");
        let wave_path = dir.path().join("wave.blend");
        let control_png = dir.path().join("control.png");
        let wave_png = dir.path().join("wave.png");
        let mut session = Session::new(eng, "mm-r2-wave-author");
        let script = format!(
            r#"
{}
const verts = [];
const faces = [];
const values = [];
for (let y = 0; y < 5; y++) {{
    for (let x = 0; x < 5; x++) {{
        verts.push([-1 + x * 0.5, -1 + y * 0.5, 0]);
        values.push(((x + y) % 2) ? 1 : 0);
    }}
}}
for (let y = 0; y < 4; y++) {{
    for (let x = 0; x < 4; x++) {{
        const a = y * 5 + x;
        faces.push([a, a + 1, a + 6, a + 5]);
    }}
}}
const me = D.meshes.new('WaveMe');
me.from_pydata(verts, [], faces);
const shade = me.attributes.new('shade', 'FLOAT', 'POINT');
shade.data.foreach_set('value', new Float32Array(values));
const ob = D.objects.new('WaveObject', me);
sc.collection.objects.link(ob);
ob.data.materials.append(D.materials.get('AttrMat'));
ob.modifiers.new('Wave', 'WAVE');
const cam = D.objects.new('Cam', D.cameras.new('Cam'));
sc.collection.objects.link(cam);
cam.location = [0, -5, 5];
cam.rotation_euler = [0.785, 0, 0];
sc.camera = cam;
"#,
            base_scene_material("shade")
        );
        session.script(&script);
        session.save(&raw);
        let bytes = std::fs::read(&raw).unwrap();
        let control = patch_wave(
            &bytes,
            14,
            &[("height", 0.0), ("width", 1.5), ("narrow", 1.5)],
        );
        let wave = patch_wave(
            &bytes,
            14,
            &[
                ("height", 0.6),
                ("width", 1.5),
                ("narrow", 1.5),
                ("speed", 0.25),
                ("damp", 10.0),
                ("falloff", 0.0),
                ("startx", 0.0),
                ("starty", 0.0),
                ("timeoffs", 0.0),
                ("lifetime", 0.0),
            ],
        );
        std::fs::write(&control_path, control).unwrap();
        std::fs::write(&wave_path, wave).unwrap();

        let mut control_session = Session::new(eng, "mm-r2-wave-control");
        control_session.open(&control_path);
        let control_slab = attribute_slabs(control_session.eng)
            .into_iter()
            .find(|slab| slab.label == ".cycles.attr.shade")
            .expect("control BAATTR01");
        let control_image = control_session.render(&control_png);

        let mut wave_session = Session::new(eng, "mm-r2-wave");
        wave_session.open(&wave_path);
        let wave_slab = attribute_slabs(wave_session.eng)
            .into_iter()
            .find(|slab| slab.label == ".cycles.attr.shade")
            .expect("wave BAATTR01");
        assert_eq!(wave_slab.owner, "WaveObject");
        assert!(!wave_slab.corners);
        assert_eq!(wave_slab.values.len(), 25);
        assert_eq!(wave_slab.values, control_slab.values);
        assert_ne!(
            wave_slab.position_hash, control_slab.position_hash,
            "Wave deformation must reach BAATTR01 position digest"
        );
        let wave_image = wave_session.render(&wave_png);
        if let (Some(control_image), Some(wave_image)) = (control_image, wave_image) {
            let mut changed = 0usize;
            for (a, b) in control_image.pixels().zip(wave_image.pixels()) {
                if a.0.iter().zip(b.0.iter()).any(|(x, y)| x.abs_diff(*y) > 8) {
                    changed += 1;
                }
            }
            assert!(changed > 64, "Wave render did not change ({changed} pixels)");
        }
    });
}

#[test]
fn unkeyframed_frame_change_and_ten_keyframed_shape_keys_preserve_attributes() {
    if !in_fresh_process() {
        return;
    }
    ensure_cycles_worker();
    shared_engine(|eng| {
        let dir = tempfile::tempdir().unwrap();

        // Case 1: Unkeyframed shape key held at 0.5 across frame 1 -> frame 50 in one session.
        let mut s1 = Session::new(eng, "mm-r2-unkeyed-f1-f50");
        s1.script(&format!(
            r#"
{}
bpy.ops.mesh.primitive_uv_sphere_add({{ segments: 24, ring_count: 16, radius: 1.5, location: [0, 0, 0] }});
const sphere = C.active_object;
const pulse = sphere.data.attributes.new('shade', 'FLOAT', 'POINT');
for (let i = 0; i < sphere.data.vertices.length; i++) pulse.data[i].value = 0.5;
sphere.data.materials.append(D.materials.get('AttrMat'));
sphere.shape_key_add({{ name: 'Basis', from_mix: false }});
const k = sphere.shape_key_add({{ name: 'Key1', from_mix: false }});
for (let i = 0; i < sphere.data.vertices.length; i++) {{
    const co = k.data[i].co;
    k.data[i].co = [co[0] * 1.1, co[1] * 1.1, co[2] * 1.1];
}}
k.value = 0.5;
const cam = D.objects.new('Cam', D.cameras.new('Cam'));
sc.collection.objects.link(cam);
cam.location = [0, -4.0, 0];
cam.rotation_euler = [Math.PI / 2, 0, 0];
sc.camera = cam;
"#,
            base_scene_material("shade")
        ));
        for frame in [1i32, 50] {
            let png = dir.path().join(format!("unkeyed_f{frame}.png"));
            if ensure_cycles_worker() {
                s1.ok(
                    "render.frame",
                    json!({"frame": frame, "path": png.to_string_lossy(), "width": 64, "height": 64}),
                );
                let img = image::open(&png).unwrap().to_rgb8();
                let center = img.get_pixel(32, 32).0;
                assert!(
                    center[0] > 140 && center[1] > 140 && center[2] > 140,
                    "unkeyframed shape key dropped attribute at frame {frame}: {center:?}"
                );
            }
        }

        // Case 2: 10 shape keys (Basis + 9 keyframed keys + deleted orphan key F-curve) at frame 1 and 268.
        let mut s2 = Session::new(eng, "mm-r2-ten-keys-f1-f268");
        s2.script(&format!(
            r#"
{}
sc.frame_end = 300;
bpy.ops.mesh.primitive_uv_sphere_add({{ segments: 24, ring_count: 16, radius: 1.5, location: [0, 0, 0] }});
const sphere = C.active_object;
const pulse = sphere.data.attributes.new('shade', 'FLOAT', 'POINT');
for (let i = 0; i < sphere.data.vertices.length; i++) pulse.data[i].value = 0.5;
sphere.data.materials.append(D.materials.get('AttrMat'));
sphere.shape_key_add({{ name: 'Basis', from_mix: false }});
for (let kIdx = 1; kIdx <= 9; kIdx++) {{
    const k = sphere.shape_key_add({{ name: 'Key' + kIdx, from_mix: false }});
    for (let i = 0; i < sphere.data.vertices.length; i++) {{
        const co = k.data[i].co;
        k.data[i].co = [co[0] * (1.0 + 0.02 * kIdx), co[1] * (1.0 + 0.02 * kIdx), co[2]];
    }}
    sc.frame_set(1);
    k.value = 0.1 * ((kIdx % 3) + 1);
    k.keyframe_insert({{ data_path: 'value', frame: 1 }});
    sc.frame_set(268);
    k.value = 0.15 * (((kIdx + 1) % 3) + 1);
    k.keyframe_insert({{ data_path: 'value', frame: 268 }});
}}
// Add and remove an 11th key after keyframing it, leaving an orphaned F-curve in Key's Action.
const orphan = sphere.shape_key_add({{ name: 'OrphanKey', from_mix: false }});
orphan.value = 0.8;
orphan.keyframe_insert({{ data_path: 'value', frame: 1 }});
sphere.shape_key_remove(orphan);
const cam = D.objects.new('Cam', D.cameras.new('Cam'));
sc.collection.objects.link(cam);
cam.location = [0, -4.0, 0];
cam.rotation_euler = [Math.PI / 2, 0, 0];
sc.camera = cam;
sc.frame_set(1);
"#,
            base_scene_material("shade")
        ));
        for frame in [1i32, 268] {
            let png = dir.path().join(format!("tenkeys_f{frame}.png"));
            if ensure_cycles_worker() {
                s2.ok(
                    "render.frame",
                    json!({"frame": frame, "path": png.to_string_lossy(), "width": 64, "height": 64}),
                );
                let img = image::open(&png).unwrap().to_rgb8();
                let center = img.get_pixel(32, 32).0;
                assert!(
                    center[0] > 140 && center[1] > 140 && center[2] > 140,
                    "10-shape-key mesh dropped attribute at frame {frame}: {center:?}"
                );
            }
        }
    });
}
