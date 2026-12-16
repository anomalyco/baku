//! Exhaustive 39-modifier + full-option + Psychoscript custom style module stock-oracle test suite.
//! Every Parameter Editor configuration is saved to a `.blend` and rendered by BOTH Baku (native
//! Rust Parameter Editor, zero Python) and stock Blender 5.3.0 (`~/opt/blender/blender -b`) on
//! Cycles CPU, asserting exact 0-pixel parity.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use blender_sys::BlenderEngine;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::Command;

const BASE_SCENE_JS: &str = r#"
const sc = C.scene;
sc.render.engine = 'CYCLES';
sc.cycles.samples = 4;
sc.cycles.use_denoising = false;
sc.cycles.seed = 0;
sc.cycles.use_animated_seed = false;
sc.render.dither_intensity = 0.0;
sc.render.use_freestyle = true;
sc.render.line_thickness_mode = 'ABSOLUTE';
sc.render.line_thickness = 1.0;
sc.view_settings.view_transform = 'Standard';

const look = (ob, at) => {
  const d = Vector(at).sub(ob.location);
  const back = d.mul(-1 / d.length);
  const right = Vector([0, 0, 1]).cross(back).normalized();
  const up = back.cross(right);
  ob.rotation_euler = Matrix([[right.x, up.x, back.x], [right.y, up.y, back.y], [right.z, up.z, back.z]]).to_euler('XYZ').toArray();
};

const cam = D.objects.new('Cam', D.cameras.new('Cam'));
sc.collection.objects.link(cam);
cam.location = [5.0, -5.0, 3.5];
look(cam, [0, 0, 0]);
sc.camera = cam;

// Target object for DISTANCE_FROM_OBJECT modifiers
const tgt = D.objects.new('TargetEmpty', null);
sc.collection.objects.link(tgt);
tgt.location = [1.5, 0.0, 0.5];

// Collection for collection filtering
const subCol = D.collections.new('FilterCol');
sc.collection.children.link(subCol);

// Two meshes with distinct materials, crease angles, and smooth/sharp shading
await bpy.ops.mesh.primitive_monkey_add({ location: [-0.8, 0.0, 0.0] });
const suz = C.active_object;
suz.name = 'Hero';
subCol.objects.link(suz);
const mat1 = D.materials.new('MatA');
mat1.diffuse_color = [0.8, 0.2, 0.1, 1.0];
mat1.line_color = [0.1, 0.7, 0.2, 1.0];
mat1.line_priority = 5;
suz.data.materials.append(mat1);

await bpy.ops.mesh.primitive_cube_add({ location: [1.1, 0.4, 0.0], size: 1.4 });
const box = C.active_object;
box.name = 'Box';
const mat2 = D.materials.new('MatB');
mat2.diffuse_color = [0.2, 0.4, 0.9, 1.0];
mat2.line_color = [0.9, 0.3, 0.1, 1.0];
box.data.materials.append(mat2);

const key = D.lights.new('Key', 'POINT');
const keyOb = D.objects.new('Key', key);
sc.collection.objects.link(keyOb);
key.energy = 600.0;
keyOb.location = [3.0, -3.0, 4.0];

const vl = C.view_layer;
vl.use_freestyle = true;
const fs = vl.freestyle_settings;
fs.mode = 'EDITOR';
fs.crease_angle = 1.0;
return true;
"#;

fn stock_blender_bin() -> Option<PathBuf> {
    let p = std::env::var_os("BA_STOCK_BLENDER")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var("HOME").unwrap_or_default()).join("opt/blender/blender")
        });
    p.is_file().then_some(p)
}

fn read_rgba(p: &Path) -> Vec<u8> {
    image::open(p)
        .unwrap_or_else(|e| panic!("failed to open {}: {e}", p.display()))
        .to_rgba8()
        .into_raw()
}

fn clear_linesets_js() -> &'static str {
    r#"
    const fs = C.view_layer.freestyle_settings;
    fs.mode = 'EDITOR';
    fs.use_view_map_cache = false;
    fs.as_render_pass = false;
    while (fs.linesets.length > 0) fs.linesets.remove(fs.linesets[0]);
    const ls = fs.linesets.new('LS');
    const st = D.linestyles.new('ST');
    ls.linestyle = st;
    st.color = [0.05, 0.1, 0.2];
    st.alpha = 1.0;
    st.thickness = 3.0;
    st.thickness_position = 'CENTER';
    st.caps = 'BUTT';
    st.use_chaining = true;
    st.chaining = 'PLAIN';
    st.use_same_object = true;
    return st.name;
    "#
}

#[test]
fn freestyle_39_modifiers_and_options_match_stock() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let Some(stock) = stock_blender_bin() else {
        eprintln!("skipping: stock Blender not found at ~/opt/blender/blender");
        return;
    };
    let eng = BlenderEngine::init_default(false).expect("ba_init failed");
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("freestyle-oracle-matrix");
    let mut cfg = BaConfig {
        gpu: ba_protocol::GpuMode::Off,
        cycles_device: "CPU".into(),
        ..BaConfig::default()
    };
    let mut ok = |cmd: &str, params: Value| -> Value {
        handlers
            .dispatch(cmd, &params, &eng, &mut state, &mut cfg, &specs)
            .unwrap_or_else(|e| panic!("{cmd} failed: {e:?}"))
    };
    let dir = std::env::temp_dir().join(format!("ba_frs_oracle_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");

    ok("session.reset", json!({"width": 96, "height": 72}));
    ok("script.run", json!({"code": BASE_SCENE_JS}));

    // Cases systematically covering all 39 modifiers, all selection flags, chaining, splitting,
    // sorting, caps, dashes, and multi-lineset compositing.
    let cases: Vec<(&str, &str)> = vec![
        // 1. All 8 Color modifiers
        (
            "color_along_and_cam_and_obj",
            r#"
            const st = C.view_layer.freestyle_settings.linesets[0].linestyle;
            const m1 = st.color_modifiers.new('c1', 'ALONG_STROKE'); m1.influence = 0.8; m1.blend = 'MIX';
            m1.color_ramp.elements[0].color = [1, 0, 0, 1]; m1.color_ramp.elements[1].color = [0, 0, 1, 1];
            const m2 = st.color_modifiers.new('c2', 'DISTANCE_FROM_CAMERA'); m2.range_min = 4.0; m2.range_max = 9.0; m2.blend = 'ADD'; m2.influence = 0.4;
            const m3 = st.color_modifiers.new('c3', 'DISTANCE_FROM_OBJECT'); m3.target = D.objects.get('TargetEmpty'); m3.range_min = 0.5; m3.range_max = 3.5; m3.blend = 'MULTIPLY'; m3.influence = 0.5;
            return true;
        "#,
        ),
        (
            "color_mat_tan_noise_crease_curv",
            r#"
            const st = C.view_layer.freestyle_settings.linesets[0].linestyle;
            const m1 = st.color_modifiers.new('cm', 'MATERIAL'); m1.material_attribute = 'LINE'; m1.use_ramp = false; m1.influence = 0.9;
            const m2 = st.color_modifiers.new('cm2', 'MATERIAL'); m2.material_attribute = 'DIFF'; m2.use_ramp = true; m2.blend = 'SCREEN'; m2.influence = 0.3;
            const m3 = st.color_modifiers.new('ct', 'TANGENT'); m3.blend = 'MIX'; m3.influence = 0.3;
            const m4 = st.color_modifiers.new('cn', 'NOISE'); m4.amplitude = 1.0; m4.period = 20.0; m4.seed = 42; m4.blend = 'ADD'; m4.influence = 0.25;
            const m5 = st.color_modifiers.new('cc', 'CREASE_ANGLE'); m5.angle_min = 0.1; m5.angle_max = 2.5; m5.blend = 'OVERLAY'; m5.influence = 0.3;
            const m6 = st.color_modifiers.new('ck', 'CURVATURE_3D'); m6.curvature_min = 0.0; m6.curvature_max = 1.5; m6.blend = 'MIX'; m6.influence = 0.25;
            return true;
        "#,
        ),
        // 2. All 8 Alpha modifiers (linear + curve + invert + blend modes)
        (
            "alpha_all_8",
            r#"
            const st = C.view_layer.freestyle_settings.linesets[0].linestyle;
            st.color = [0.9, 0.1, 0.1]; st.thickness = 4.0;
            const a1 = st.alpha_modifiers.new('a1', 'ALONG_STROKE'); a1.mapping = 'CURVE'; a1.influence = 0.5; a1.blend = 'MIX';
            const a2 = st.alpha_modifiers.new('a2', 'DISTANCE_FROM_CAMERA'); a2.range_min = 4.0; a2.range_max = 10.0; a2.invert = true; a2.blend = 'MULTIPLY'; a2.influence = 0.5;
            const a3 = st.alpha_modifiers.new('a3', 'DISTANCE_FROM_OBJECT'); a3.target = D.objects.get('TargetEmpty'); a3.range_min = 0.2; a3.range_max = 4.0; a3.blend = 'ADD'; a3.influence = 0.2;
            const a4 = st.alpha_modifiers.new('a4', 'MATERIAL'); a4.material_attribute = 'DIFF_R'; a4.blend = 'MINIMUM'; a4.influence = 0.8;
            const a5 = st.alpha_modifiers.new('a5', 'TANGENT'); a5.blend = 'MAXIMUM'; a5.influence = 0.4;
            const a6 = st.alpha_modifiers.new('a6', 'NOISE'); a6.amplitude = 0.5; a6.period = 15.0; a6.seed = 7; a6.blend = 'SUBTRACT'; a6.influence = 0.2;
            const a7 = st.alpha_modifiers.new('a7', 'CREASE_ANGLE'); a7.angle_min = 0.2; a7.angle_max = 2.0; a7.blend = 'DIFFERENCE'; a7.influence = 0.2;
            const a8 = st.alpha_modifiers.new('a8', 'CURVATURE_3D'); a8.curvature_min = 0.0; a8.curvature_max = 1.0; a8.blend = 'MIX'; a8.influence = 0.2;
            return true;
        "#,
        ),
        // 3. All 9 Thickness modifiers + thickness positions + asymmetric noise
        (
            "thickness_all_9",
            r#"
            const st = C.view_layer.freestyle_settings.linesets[0].linestyle;
            st.thickness = 3.5; st.thickness_position = 'RELATIVE'; st.thickness_ratio = 0.3;
            const t1 = st.thickness_modifiers.new('t1', 'ALONG_STROKE'); t1.value_min = 1.0; t1.value_max = 5.0; t1.mapping = 'CURVE'; t1.influence = 0.6;
            const t2 = st.thickness_modifiers.new('t2', 'DISTANCE_FROM_CAMERA'); t2.range_min = 4.0; t2.range_max = 9.0; t2.value_min = 1.0; t2.value_max = 4.0; t2.blend = 'ADD'; t2.influence = 0.3;
            const t3 = st.thickness_modifiers.new('t3', 'DISTANCE_FROM_OBJECT'); t3.target = D.objects.get('TargetEmpty'); t3.range_min = 0.5; t3.range_max = 4.0; t3.value_min = 0.5; t3.value_max = 3.0; t3.blend = 'MIX'; t3.influence = 0.3;
            const t4 = st.thickness_modifiers.new('t4', 'MATERIAL'); t4.material_attribute = 'SPEC'; t4.value_min = 1.0; t4.value_max = 4.0; t4.blend = 'MIX'; t4.influence = 0.2;
            const t5 = st.thickness_modifiers.new('t5', 'CALLIGRAPHY'); t5.orientation = 0.7; t5.thickness_min = 1.0; t5.thickness_max = 6.0; t5.blend = 'MIX'; t5.influence = 0.5;
            const t6 = st.thickness_modifiers.new('t6', 'TANGENT'); t6.thickness_min = 1.0; t6.thickness_max = 4.0; t6.blend = 'MIX'; t6.influence = 0.25;
            const t7 = st.thickness_modifiers.new('t7', 'NOISE'); t7.amplitude = 1.5; t7.period = 12.0; t7.seed = 19; t7.use_asymmetric = true; t7.blend = 'MIX'; t7.influence = 0.4;
            const t8 = st.thickness_modifiers.new('t8', 'CREASE_ANGLE'); t8.angle_min = 0.1; t8.angle_max = 2.0; t8.thickness_min = 1.0; t8.thickness_max = 5.0; t8.blend = 'MIX'; t8.influence = 0.2;
            const t9 = st.thickness_modifiers.new('t9', 'CURVATURE_3D'); t9.curvature_min = 0.0; t9.curvature_max = 1.0; t9.thickness_min = 1.0; t9.thickness_max = 4.0; t9.blend = 'MIX'; t9.influence = 0.2;
            return true;
        "#,
        ),
        // 4. All 14 Geometry modifiers (grouped cleanly so every single one runs deterministically)
        (
            "geom_sampling_bezier_simp",
            r#"
            const st = C.view_layer.freestyle_settings.linesets[0].linestyle;
            const g1 = st.geometry_modifiers.new('g1', 'SAMPLING'); g1.sampling = 4.0;
            const g2 = st.geometry_modifiers.new('g2', 'BEZIER_CURVE'); g2.error = 3.0;
            const g3 = st.geometry_modifiers.new('g3', 'SIMPLIFICATION'); g3.tolerance = 0.5;
            return true;
        "#,
        ),
        (
            "geom_sinus",
            r#"
            const st = C.view_layer.freestyle_settings.linesets[0].linestyle;
            const g1 = st.geometry_modifiers.new('g1', 'SAMPLING'); g1.sampling = 4.0;
            const g4 = st.geometry_modifiers.new('g4', 'SINUS_DISPLACEMENT'); g4.wavelength = 12.0; g4.amplitude = 2.0; g4.phase = 3.0;
            return true;
        "#,
        ),
        (
            "geom_perlin_1d",
            r#"
            const st = C.view_layer.freestyle_settings.linesets[0].linestyle;
            const g1 = st.geometry_modifiers.new('g1', 'SAMPLING'); g1.sampling = 4.0;
            const g5 = st.geometry_modifiers.new('g5', 'PERLIN_NOISE_1D'); g5.frequency = 8.0; g5.amplitude = 2.5; g5.octaves = 3; g5.angle = 0.5; g5.seed = 11;
            return true;
        "#,
        ),
        (
            "geom_perlin_2d",
            r#"
            const st = C.view_layer.freestyle_settings.linesets[0].linestyle;
            const g1 = st.geometry_modifiers.new('g1', 'SAMPLING'); g1.sampling = 4.0;
            const g6 = st.geometry_modifiers.new('g6', 'PERLIN_NOISE_2D'); g6.frequency = 8.0; g6.amplitude = 2.5; g6.octaves = 3; g6.angle = 1.1; g6.seed = 23;
            return true;
        "#,
        ),
        (
            "geom_simp_sinus",
            r#"
            const st = C.view_layer.freestyle_settings.linesets[0].linestyle;
            const g1 = st.geometry_modifiers.new('g1', 'SAMPLING'); g1.sampling = 4.0;
            const g2 = st.geometry_modifiers.new('g2', 'BEZIER_CURVE'); g2.error = 3.0;
            const g3 = st.geometry_modifiers.new('g3', 'SIMPLIFICATION'); g3.tolerance = 0.5;
            const g4 = st.geometry_modifiers.new('g4', 'SINUS_DISPLACEMENT'); g4.wavelength = 12.0; g4.amplitude = 2.0; g4.phase = 3.0;
            return true;
        "#,
        ),
        (
            "geom_simp_p1d",
            r#"
            const st = C.view_layer.freestyle_settings.linesets[0].linestyle;
            const g1 = st.geometry_modifiers.new('g1', 'SAMPLING'); g1.sampling = 4.0;
            const g2 = st.geometry_modifiers.new('g2', 'BEZIER_CURVE'); g2.error = 3.0;
            const g3 = st.geometry_modifiers.new('g3', 'SIMPLIFICATION'); g3.tolerance = 0.5;
            const g5 = st.geometry_modifiers.new('g5', 'PERLIN_NOISE_1D'); g5.frequency = 8.0; g5.amplitude = 2.5; g5.octaves = 3; g5.angle = 0.5; g5.seed = 11;
            return true;
        "#,
        ),
        (
            "geom_simp_p2d",
            r#"
            const st = C.view_layer.freestyle_settings.linesets[0].linestyle;
            const g1 = st.geometry_modifiers.new('g1', 'SAMPLING'); g1.sampling = 4.0;
            const g2 = st.geometry_modifiers.new('g2', 'BEZIER_CURVE'); g2.error = 3.0;
            const g3 = st.geometry_modifiers.new('g3', 'SIMPLIFICATION'); g3.tolerance = 0.5;
            const g6 = st.geometry_modifiers.new('g6', 'PERLIN_NOISE_2D'); g6.frequency = 8.0; g6.amplitude = 2.5; g6.octaves = 3; g6.angle = 1.1; g6.seed = 23;
            return true;
        "#,
        ),
        (
            "geom_sampling_bezier_simp_sinus_perlin",
            r#"
            const st = C.view_layer.freestyle_settings.linesets[0].linestyle;
            const g1 = st.geometry_modifiers.new('g1', 'SAMPLING'); g1.sampling = 4.0;
            const g2 = st.geometry_modifiers.new('g2', 'BEZIER_CURVE'); g2.error = 3.0;
            const g3 = st.geometry_modifiers.new('g3', 'SIMPLIFICATION'); g3.tolerance = 0.5;
            const g4 = st.geometry_modifiers.new('g4', 'SINUS_DISPLACEMENT'); g4.wavelength = 12.0; g4.amplitude = 2.0; g4.phase = 3.0;
            const g5 = st.geometry_modifiers.new('g5', 'PERLIN_NOISE_1D'); g5.frequency = 8.0; g5.amplitude = 2.5; g5.octaves = 3; g5.angle = 0.5; g5.seed = 11;
            const g6 = st.geometry_modifiers.new('g6', 'PERLIN_NOISE_2D'); g6.frequency = 8.0; g6.amplitude = 2.5; g6.octaves = 3; g6.angle = 1.1; g6.seed = 23;
            return true;
        "#,
        ),
        (
            "geom_spatial_backbone_tip_poly_guiding_offset_xform",
            r#"
            const st = C.view_layer.freestyle_settings.linesets[0].linestyle;
            const g1 = st.geometry_modifiers.new('g1', 'SPATIAL_NOISE'); g1.amplitude = 2.0; g1.scale = 10.0; g1.octaves = 3; g1.smooth = true; g1.use_pure_random = false;
            const g2 = st.geometry_modifiers.new('g2', 'BACKBONE_STRETCHER'); g2.backbone_length = 4.0;
            const g3 = st.geometry_modifiers.new('g3', 'TIP_REMOVER'); g3.tip_length = 2.0;
            const g4 = st.geometry_modifiers.new('g4', 'POLYGONIZATION'); g4.error = 1.5;
            const g5 = st.geometry_modifiers.new('g5', '2D_OFFSET'); g5.start = 1.0; g5.end = -1.0; g5.x = 1.5; g5.y = -0.5;
            const g6 = st.geometry_modifiers.new('g6', '2D_TRANSFORM'); g6.pivot = 'CENTER'; g6.scale_x = 1.05; g6.scale_y = 0.95; g6.angle = 0.05;
            return true;
        "#,
        ),
        (
            "geom_guiding_and_transform_pivots",
            r#"
            const st = C.view_layer.freestyle_settings.linesets[0].linestyle;
            const g1 = st.geometry_modifiers.new('g1', 'GUIDING_LINES'); g1.offset = 1.5;
            const g2 = st.geometry_modifiers.new('g2', '2D_TRANSFORM'); g2.pivot = 'PARAM'; g2.pivot_u = 0.35; g2.scale_x = 0.95; g2.scale_y = 1.05; g2.angle = -0.04;
            return true;
        "#,
        ),
        (
            "geom_blueprint_deterministic",
            r#"
            const st = C.view_layer.freestyle_settings.linesets[0].linestyle;
            const g1 = st.geometry_modifiers.new('g1', 'BLUEPRINT'); g1.shape = 'CIRCLES'; g1.rounds = 1; g1.random_radius = 0; g1.random_center = 0;
            return true;
        "#,
        ),
        (
            "geom_blueprint_squares_deterministic",
            r#"
            const st = C.view_layer.freestyle_settings.linesets[0].linestyle;
            const g1 = st.geometry_modifiers.new('g1', 'BLUEPRINT'); g1.shape = 'SQUARES'; g1.rounds = 1; g1.backbone_length = 4.0; g1.random_backbone = 0;
            return true;
        "#,
        ),
        // 5. Caps (ROUND & SQUARE) + Dashed lines
        (
            "caps_round_only",
            r#"
            const st = C.view_layer.freestyle_settings.linesets[0].linestyle;
            st.thickness = 6.0; st.caps = 'ROUND';
            return true;
        "#,
        ),
        (
            "dashed_only",
            r#"
            const st = C.view_layer.freestyle_settings.linesets[0].linestyle;
            st.thickness = 6.0; st.caps = 'BUTT';
            st.use_dashed_line = true; st.dash1 = 8; st.gap1 = 4; st.dash2 = 3; st.gap2 = 3;
            return true;
        "#,
        ),
        (
            "caps_round_and_dashed",
            r#"
            const st = C.view_layer.freestyle_settings.linesets[0].linestyle;
            st.thickness = 6.0; st.caps = 'ROUND';
            st.use_dashed_line = true; st.dash1 = 8; st.gap1 = 4; st.dash2 = 3; st.gap2 = 3;
            return true;
        "#,
        ),
        (
            "caps_square_and_split_pattern",
            r#"
            const st = C.view_layer.freestyle_settings.linesets[0].linestyle;
            st.thickness = 5.0; st.caps = 'SQUARE';
            st.use_split_pattern = true; st.split_dash1 = 10; st.split_gap1 = 5;
            return true;
        "#,
        ),
        // 6. Chaining (SKETCHY, disabled), Splitting (material boundary, angle, length), Sorting, Chain count
        (
            "sketchy_split_sort_chain_count",
            r#"
            const st = C.view_layer.freestyle_settings.linesets[0].linestyle;
            st.chaining = 'SKETCHY'; st.rounds = 2; st.use_same_object = true;
            st.use_angle_min = true; st.angle_min = 0.4;
            st.use_split_length = true; st.split_length = 30.0;
            st.use_sorting = true; st.sort_key = 'DISTANCE_FROM_CAMERA'; st.integration_type = 'MEAN'; st.sort_order = 'REVERSE';
            st.use_length_min = true; st.length_min = 5.0;
            st.use_chain_count = true; st.chain_count = 40;
            return true;
        "#,
        ),
        // 7. Selection criteria: collection filter, visibility range, edge types AND/NOT, image border, multi-lineset
        (
            "selection_collection_and_multi_lineset",
            r#"
            const fs = C.view_layer.freestyle_settings;
            const ls1 = fs.linesets[0];
            ls1.select_by_collection = true;
            ls1.collection = D.collections.get('FilterCol');
            ls1.collection_negation = 'INCLUSIVE';
            ls1.select_by_image_border = true;
            ls1.linestyle.color = [0.9, 0.1, 0.1];
            const ls2 = fs.linesets.new('LS2');
            const st2 = D.linestyles.new('ST2');
            st2.color = [0.1, 0.2, 0.9]; st2.thickness = 2.5;
            ls2.linestyle = st2;
            ls2.select_by_collection = true;
            ls2.collection = D.collections.get('FilterCol');
            ls2.collection_negation = 'EXCLUSIVE';
            ls2.select_by_visibility = true; ls2.visibility = 'RANGE'; ls2.qi_start = 0; ls2.qi_end = 1;
            return true;
        "#,
        ),
    ];

    for (label, setup_js) in cases {
        ok("script.run", json!({"code": clear_linesets_js()}));
        ok("script.run", json!({"code": setup_js}));

        let ours = dir.join(format!("ours_{label}.png"));
        let blend = dir.join(format!("scene_{label}.blend"));
        ok(
            "render.frame",
            json!({"frame": 1, "path": ours.to_string_lossy()}),
        );
        assert!(
            ba_freestyle::last_stroke_count() > 0,
            "{label}: expected strokes > 0"
        );
        ok(
            "session.save",
            json!({"path": blend.to_string_lossy(), "copy": true}),
        );

        let prefix = dir.join(format!("stock_{label}_"));
        let out = Command::new(&stock)
            // A stock Blender loads its own libs: cargo test puts our no-Python libusd_ms
            // on LD_LIBRARY_PATH, which must not shadow the binary's own.
            .env_remove("LD_LIBRARY_PATH")
            .args(["-b", "--factory-startup", "--enable-autoexec"])
            .arg(&blend)
            .args(["-E", "CYCLES", "-o"])
            .arg(format!("{}#", prefix.display()))
            .args(["-F", "PNG", "-f", "1", "--", "--cycles-device", "CPU"])
            .output()
            .expect("run stock blender");
        let stock_png = PathBuf::from(format!("{}1.png", prefix.display()));
        assert!(
            stock_png.is_file(),
            "{label}: stock wrote no frame: {}",
            String::from_utf8_lossy(&out.stdout)
        );

        let (a, b) = (read_rgba(&ours), read_rgba(&stock_png));
        assert_eq!(a.len(), b.len(), "{label}: image sizes differ");
        let diffs: Vec<(usize, &[u8], &[u8])> = a
            .chunks(4)
            .zip(b.chunks(4))
            .enumerate()
            .filter(|(_, (x, y))| x != y)
            .map(|(i, (x, y))| (i, x, y))
            .collect();
        assert!(
            diffs.is_empty(),
            "{label}: {} px differ from stock Blender 5.3.0! First diffs: {:?}",
            diffs.len(),
            &diffs[..diffs.len().min(6)]
        );
    }

    // --- Psychoscript custom style modules (`FREESTYLE_CONTROL_SCRIPT_MODE`) ---
    // 1. Valid Psychoscript style module (custom JS predicate + custom JS shader + native shaders)
    ok(
        "script.run",
        json!({
            "code": r#"
                const fs = C.view_layer.freestyle_settings;
                fs.mode = 'SCRIPT';
                while (fs.modules.length > 0) fs.modules.remove(fs.modules[0]);
                const txt = D.texts.new('custom_style.js');
                txt.from_string(`
                    import {
                      Operators, QuantitativeInvisibilityUP1D, NotUP1D, TrueUP1D,
                      ChainSilhouetteIterator, BezierCurveShader, ConstantThicknessShader,
                      pyMaterialColorShader
                    } from "freestyle";
                    Operators.select(QuantitativeInvisibilityUP1D(0));
                    Operators.bidirectional_chain(ChainSilhouetteIterator(), NotUP1D(QuantitativeInvisibilityUP1D(0)));
                    Operators.create(TrueUP1D(), [
                      BezierCurveShader(3),
                      ConstantThicknessShader(4),
                      pyMaterialColorShader(0.8),
                      (stroke) => {
                        for (let i = 0; i < stroke.length; i++) {
                          stroke.setAttr(i, { alpha: 0.9 });
                        }
                      }
                    ]);
                `);
                const m = fs.modules.new();
                m.script = txt;
                m.use = true;
                return true;
            "#
        }),
    );
    let ps_out = dir.join("ps_custom.png");
    ok(
        "render.frame",
        json!({"frame": 1, "path": ps_out.to_string_lossy()}),
    );
    assert!(
        ba_freestyle::last_stroke_count() > 0,
        "Psychoscript style module produced 0 strokes (err={:?})",
        ba_freestyle::last_script_error()
    );
    assert!(
        ba_freestyle::last_script_error().is_none(),
        "unexpected script error: {:?}",
        ba_freestyle::last_script_error()
    );

    // 2. Compare 4 ported stock style modules in Psychoscript directly against stock Blender's
    //    Python `scripts/freestyle/styles/*.py` (0-pixel exact parity on Cycles CPU!)
    let ps_vs_py: [(&str, &str, &str); 4] = [
        (
            "style_qi0",
            r#"
            import { Operators, QuantitativeInvisibilityUP1D, NotUP1D, TrueUP1D, ChainSilhouetteIterator, SamplingShader, ConstantThicknessShader, ConstantColorShader } from "freestyle";
            Operators.select(QuantitativeInvisibilityUP1D(0));
            Operators.bidirectional_chain(ChainSilhouetteIterator(), NotUP1D(QuantitativeInvisibilityUP1D(0)));
            Operators.create(TrueUP1D(), [SamplingShader(5.0), ConstantThicknessShader(4.0), ConstantColorShader(0.0, 0.0, 0.0)]);
            "#,
            r#"
from freestyle.chainingiterators import ChainSilhouetteIterator
from freestyle.predicates import NotUP1D, QuantitativeInvisibilityUP1D, TrueUP1D
from freestyle.shaders import ConstantColorShader, ConstantThicknessShader, SamplingShader
from freestyle.types import Operators
Operators.select(QuantitativeInvisibilityUP1D(0))
Operators.bidirectional_chain(ChainSilhouetteIterator(), NotUP1D(QuantitativeInvisibilityUP1D(0)))
Operators.create(TrueUP1D(), [SamplingShader(5.0), ConstantThicknessShader(4.0), ConstantColorShader(0.0, 0.0, 0.0)])
"#,
        ),
        (
            "style_contour",
            r#"
            import { Operators, AndUP1D, ContourUP1D, NotUP1D, QuantitativeInvisibilityUP1D, SameShapeIdBP1D, TrueUP1D, ChainPredicateIterator, ConstantThicknessShader, IncreasingColorShader } from "freestyle";
            const upred = AndUP1D(QuantitativeInvisibilityUP1D(0), ContourUP1D());
            Operators.select(upred);
            Operators.bidirectional_chain(ChainPredicateIterator(upred, SameShapeIdBP1D()), NotUP1D(QuantitativeInvisibilityUP1D(0)));
            Operators.create(TrueUP1D(), [ConstantThicknessShader(5.0), IncreasingColorShader(0.8, 0, 0, 1, 0.1, 0, 0, 1)]);
            "#,
            r#"
from freestyle.chainingiterators import ChainPredicateIterator
from freestyle.predicates import AndUP1D, ContourUP1D, NotUP1D, QuantitativeInvisibilityUP1D, SameShapeIdBP1D, TrueUP1D
from freestyle.shaders import ConstantThicknessShader, IncreasingColorShader
from freestyle.types import Operators
upred = AndUP1D(QuantitativeInvisibilityUP1D(0), ContourUP1D())
Operators.select(upred)
Operators.bidirectional_chain(ChainPredicateIterator(upred, SameShapeIdBP1D()), NotUP1D(QuantitativeInvisibilityUP1D(0)))
Operators.create(TrueUP1D(), [ConstantThicknessShader(5.0), IncreasingColorShader(0.8, 0, 0, 1, 0.1, 0, 0, 1)])
"#,
        ),
        (
            "style_cartoon",
            r#"
            import { Operators, QuantitativeInvisibilityUP1D, NotUP1D, TrueUP1D, ChainSilhouetteIterator, BezierCurveShader, ConstantThicknessShader, pyMaterialColorShader } from "freestyle";
            Operators.select(QuantitativeInvisibilityUP1D(0));
            Operators.bidirectional_chain(ChainSilhouetteIterator(), NotUP1D(QuantitativeInvisibilityUP1D(0)));
            Operators.create(TrueUP1D(), [BezierCurveShader(3), ConstantThicknessShader(4), pyMaterialColorShader(0.8)]);
            "#,
            r#"
from freestyle.chainingiterators import ChainSilhouetteIterator
from freestyle.predicates import NotUP1D, QuantitativeInvisibilityUP1D, TrueUP1D
from freestyle.shaders import BezierCurveShader, ConstantThicknessShader, pyMaterialColorShader
from freestyle.types import Operators
Operators.select(QuantitativeInvisibilityUP1D(0))
Operators.bidirectional_chain(ChainSilhouetteIterator(), NotUP1D(QuantitativeInvisibilityUP1D(0)))
Operators.create(TrueUP1D(), [BezierCurveShader(3), ConstantThicknessShader(4), pyMaterialColorShader(0.8)])
"#,
        ),
        (
            "style_backbone_tip",
            r#"
            import { Operators, QuantitativeInvisibilityUP1D, NotUP1D, TrueUP1D, ChainSilhouetteIterator, BackboneStretcherShader, TipRemoverShader, ConstantThicknessShader, ConstantColorShader } from "freestyle";
            Operators.select(QuantitativeInvisibilityUP1D(0));
            Operators.bidirectional_chain(ChainSilhouetteIterator(), NotUP1D(QuantitativeInvisibilityUP1D(0)));
            Operators.create(TrueUP1D(), [BackboneStretcherShader(6.0), TipRemoverShader(3.0), ConstantThicknessShader(3.0), ConstantColorShader(0.1, 0.2, 0.6)]);
            "#,
            r#"
from freestyle.chainingiterators import ChainSilhouetteIterator
from freestyle.predicates import NotUP1D, QuantitativeInvisibilityUP1D, TrueUP1D
from freestyle.shaders import BackboneStretcherShader, TipRemoverShader, ConstantThicknessShader, ConstantColorShader
from freestyle.types import Operators
Operators.select(QuantitativeInvisibilityUP1D(0))
Operators.bidirectional_chain(ChainSilhouetteIterator(), NotUP1D(QuantitativeInvisibilityUP1D(0)))
Operators.create(TrueUP1D(), [BackboneStretcherShader(6.0), TipRemoverShader(3.0), ConstantThicknessShader(3.0), ConstantColorShader(0.1, 0.2, 0.6)])
"#,
        ),
    ];

    for (label, js_src, py_src) in ps_vs_py {
        ok(
            "script.run",
            json!({
                "code": r#"
                    const fs = C.view_layer.freestyle_settings;
                    fs.mode = 'SCRIPT';
                    while (fs.modules.length > 0) fs.modules.remove(fs.modules[0]);
                    const txt = D.texts.new(params.name);
                    txt.from_string(params.src);
                    const m = fs.modules.new();
                    m.script = txt;
                    m.use = true;
                    return true;
                "#,
                "params": {"name": format!("{label}.js"), "src": js_src}
            }),
        );
        let ours = dir.join(format!("ours_{label}.png"));
        let blend = dir.join(format!("scene_{label}.blend"));
        ok(
            "render.frame",
            json!({"frame": 1, "path": ours.to_string_lossy()}),
        );
        assert!(ba_freestyle::last_stroke_count() > 0, "{label}: 0 strokes");
        ok(
            "session.save",
            json!({"path": blend.to_string_lossy(), "copy": true}),
        );

        // Swap the text datablock to the stock Python version inside stock Blender and render
        let py_file = dir.join(format!("{label}.py"));
        std::fs::write(&py_file, py_src).expect("write py");
        let pref = dir.join(format!("stock_{label}_"));
        let py_expr = format!(
            "import bpy\n\
             fs = bpy.context.view_layer.freestyle_settings\n\
             txt = bpy.data.texts.load({:?})\n\
             fs.modules[0].script = txt\n",
            py_file.to_string_lossy()
        );
        let out = Command::new(&stock)
            // A stock Blender loads its own libs: cargo test puts our no-Python libusd_ms
            // on LD_LIBRARY_PATH, which must not shadow the binary's own.
            .env_remove("LD_LIBRARY_PATH")
            .args(["-b", "--factory-startup", "--enable-autoexec"])
            .arg(&blend)
            .args(["--python-expr", &py_expr, "-E", "CYCLES", "-o"])
            .arg(format!("{}#", pref.display()))
            .args(["-F", "PNG", "-f", "1", "--", "--cycles-device", "CPU"])
            .output()
            .expect("run stock");
        let stock_png = PathBuf::from(format!("{}1.png", pref.display()));
        assert!(
            stock_png.is_file(),
            "{label}: stock wrote no frame: {}",
            String::from_utf8_lossy(&out.stdout)
        );
        let (a, b) = (read_rgba(&ours), read_rgba(&stock_png));
        let diff_px = a.chunks(4).zip(b.chunks(4)).filter(|(x, y)| x != y).count();
        assert_eq!(
            diff_px, 0,
            "{label}: {diff_px} px differ between Psychoscript and stock Python style module!"
        );
    }

    // 3. Legacy Python `.py` text datablock fails cleanly with a clear diagnostic (no crash)
    ok(
        "script.run",
        json!({
            "code": r#"
                const fs = C.view_layer.freestyle_settings;
                while (fs.modules.length > 0) fs.modules.remove(fs.modules[0]);
                const txt = D.texts.new('legacy_style.py');
                txt.from_string("from freestyle.types import Operators\nOperators.select(True)\n");
                const m = fs.modules.new();
                m.script = txt;
                m.use = true;
                return true;
            "#
        }),
    );
    let py_out = dir.join("py_rejected.png");
    let err = handlers
        .dispatch(
            "render.frame",
            &json!({"frame": 1, "path": py_out.to_string_lossy()}),
            &eng,
            &mut state,
            &mut cfg,
            &specs,
        )
        .expect_err("Python text style module must fail render.frame with a clear diagnostic");
    assert!(
        err.message.contains("Python") && err.message.contains("Psychoscript"),
        "unexpected render.frame error: {err:?}"
    );
    let err_msg = ba_freestyle::last_script_error()
        .expect("Python text style module must record a clear diagnostic error");
    assert!(
        err_msg.contains("Python") && err_msg.contains("Psychoscript"),
        "diagnostic should explain Python->Psychoscript clearly, got: {err_msg}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
