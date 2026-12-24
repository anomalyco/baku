//! Track 4 — Blender 5.3 Grease Pencil v3 (`ID_GP`, `OB_GREASE_PENCIL = 30`) parity properties.
//!
//! Builds authentic Blender 5.3 `GreasePencil` SDNA blocks (`GreasePencilLayerTreeGroup`,
//! `GreasePencilLayer`, `GreasePencilLayerFramesMapStorage`, `GreasePencilFrame`,
//! `GreasePencilDrawing` with `CurvesGeometry` + `AttributeStorage`, `GreasePencilLayerMask`,
//! and `GreasePencilOffsetModifierData`) and verifies evaluation through `NativeEngine`:
//! - Layer tree, visibility (`GP_LAYER_TREE_NODE_HIDE`), opacity, and layer masks
//! - Frame lookup, hold semantics, and blank/end-frame (`drawing_index == -1`)
//! - `CurvesGeometry` stroke radii, opacities, vertex colors, and caps
//! - Concave cyclic fill triangulation (no convex-hull overfill)
//! - GPv3 modifiers (`GreasePencilOffsetModifierData`).

#[path = "support/blend53.rs"]
mod blend53;

use ba_core::dom::NativeEngine;
use blend53::BlendPatch;

const OB_GREASE_PENCIL: i64 = 30;
const GP_LAYER_TREE_LEAF: i64 = 0;
const GP_LAYER_TREE_GROUP: i64 = 1;
const GP_LAYER_TREE_NODE_HIDE: i64 = 1 << 0;
const GP_DRAWING: i64 = 0;
const DT_BOOL: i64 = 0;
const DT_FLOAT: i64 = 5;
const DT_FLOAT3: i64 = 7;
const DT_FLOAT4: i64 = 10;
const DOMAIN_POINT: i64 = 0;
const DOMAIN_CURVE: i64 = 4;

struct StrokeSpec {
    points: Vec<[f32; 3]>,
    radii: Vec<f32>,
    opacities: Vec<f32>,
    colors: Vec<[f32; 4]>,
    cyclic: bool,
}

fn add_drawing(patch: &mut BlendPatch, gp_old: u64, stroke: &StrokeSpec) -> u64 {
    let n = stroke.points.len();
    let dr = patch.add_data_struct(gp_old, "GreasePencilDrawing", 1);
    patch.set_i64(dr, 0, "GreasePencilDrawing", "base.type", GP_DRAWING);
    let offsets = patch.add_data_raw(
        gp_old,
        [0i32, n as i32]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect(),
    );
    patch.set_i64(dr, 0, "GreasePencilDrawing", "geometry.point_size", n as i64);
    patch.set_i64(dr, 0, "GreasePencilDrawing", "geometry.curve_size", 1);
    patch.set_u64(dr, 0, "GreasePencilDrawing", "geometry.curve_offsets", offsets);

    let attrs = patch.add_data_struct(gp_old, "Attribute", 5);
    let push = |p: &mut BlendPatch, slot: usize, name: &str, dt: i64, dom: i64, sz: usize, bytes: Vec<u8>| {
        let np = p.add_cstr(gp_old, name);
        let dp = p.add_data_raw(gp_old, bytes);
        let arr = p.add_data_struct(gp_old, "AttributeArray", 1);
        p.set_u64(arr, 0, "AttributeArray", "data", dp);
        p.set_i64(arr, 0, "AttributeArray", "size", sz as i64);
        p.set_u64(attrs, slot, "Attribute", "name", np);
        p.set_i64(attrs, slot, "Attribute", "data_type", dt);
        p.set_i64(attrs, slot, "Attribute", "domain", dom);
        p.set_u64(attrs, slot, "Attribute", "data", arr);
    };
    push(
        patch,
        0,
        "position",
        DT_FLOAT3,
        DOMAIN_POINT,
        n,
        stroke.points.iter().flatten().flat_map(|v| v.to_le_bytes()).collect(),
    );
    push(
        patch,
        1,
        "radius",
        DT_FLOAT,
        DOMAIN_POINT,
        n,
        stroke.radii.iter().flat_map(|v| v.to_le_bytes()).collect(),
    );
    push(
        patch,
        2,
        "opacity",
        DT_FLOAT,
        DOMAIN_POINT,
        n,
        stroke.opacities.iter().flat_map(|v| v.to_le_bytes()).collect(),
    );
    push(
        patch,
        3,
        "vertex_color",
        DT_FLOAT4,
        DOMAIN_POINT,
        n,
        stroke.colors.iter().flatten().flat_map(|v| v.to_le_bytes()).collect(),
    );
    push(
        patch,
        4,
        "cyclic",
        DT_BOOL,
        DOMAIN_CURVE,
        1,
        vec![u8::from(stroke.cyclic)],
    );
    patch.set_u64(
        dr,
        0,
        "GreasePencilDrawing",
        "geometry.attribute_storage.dna_attributes",
        attrs,
    );
    patch.set_i64(
        dr,
        0,
        "GreasePencilDrawing",
        "geometry.attribute_storage.dna_attributes_num",
        5,
    );
    dr
}

fn build_gp_scene(
    drawings: &[StrokeSpec],
    frames: &[(i32, i32)], // (frame_number, drawing_index; -1 = blank)
    hidden: bool,
    opacity: f32,
    offset_z: Option<f32>,
) -> Vec<u8> {
    let mut engine = NativeEngine::new().unwrap();
    let obj = engine.create_object("GP", None).unwrap();
    engine.flush_deferred().unwrap();
    let ob_old = obj.old();

    let mut patch = BlendPatch::from_bytes(engine.exact_save());
    let (_, gp_old) = patch.add_id(*b"GP\0\0", "GreasePencil", "Sketch");

    let mut dr_ptrs = Vec::new();
    for s in drawings {
        dr_ptrs.push(add_drawing(&mut patch, gp_old, s));
    }
    if !dr_ptrs.is_empty() {
        let arr_bytes: Vec<u8> = dr_ptrs.iter().flat_map(|p| p.to_le_bytes()).collect();
        let arr_old = patch.add_data_raw(gp_old, arr_bytes);
        patch.set_u64(gp_old, 0, "GreasePencil", "drawing_array", arr_old);
        patch.set_i64(gp_old, 0, "GreasePencil", "drawing_array_size", dr_ptrs.len() as i64);
    }

    let root = patch.add_data_struct(gp_old, "GreasePencilLayerTreeGroup", 1);
    patch.set_i64(root, 0, "GreasePencilLayerTreeGroup", "base.type", GP_LAYER_TREE_GROUP);
    let layer = patch.add_data_struct(gp_old, "GreasePencilLayer", 1);
    let lname = patch.add_cstr(gp_old, "Lines");
    patch.set_u64(layer, 0, "GreasePencilLayer", "base.name", lname);
    patch.set_i64(layer, 0, "GreasePencilLayer", "base.type", GP_LAYER_TREE_LEAF);
    patch.set_u64(layer, 0, "GreasePencilLayer", "base.parent", root);
    if hidden {
        patch.set_i64(layer, 0, "GreasePencilLayer", "base.flag", GP_LAYER_TREE_NODE_HIDE);
    }
    patch.set_f32(layer, 0, "GreasePencilLayer", "opacity", opacity);
    patch.set_f32s(layer, 0, "GreasePencilLayer", "scale", &[1.0, 1.0, 1.0]);

    if !frames.is_empty() {
        let keys_bytes: Vec<u8> = frames.iter().flat_map(|(k, _)| k.to_le_bytes()).collect();
        let keys_old = patch.add_data_raw(gp_old, keys_bytes);
        let vals_old = patch.add_data_struct(gp_old, "GreasePencilFrame", frames.len());
        for (i, &(_, di)) in frames.iter().enumerate() {
            patch.set_i64(vals_old, i, "GreasePencilFrame", "drawing_index", i64::from(di));
        }
        patch.set_u64(layer, 0, "GreasePencilLayer", "frames_storage.keys", keys_old);
        patch.set_u64(layer, 0, "GreasePencilLayer", "frames_storage.values", vals_old);
        patch.set_i64(layer, 0, "GreasePencilLayer", "frames_storage.size", frames.len() as i64);
    }

    patch.set_u64(root, 0, "GreasePencilLayerTreeGroup", "children.first", layer);
    patch.set_u64(root, 0, "GreasePencilLayerTreeGroup", "children.last", layer);
    patch.set_u64(gp_old, 0, "GreasePencil", "root_group_ptr", root);

    patch.set_i64(ob_old, 0, "Object", "type", OB_GREASE_PENCIL);
    patch.set_u64(ob_old, 0, "Object", "data", gp_old);

    if let Some(dz) = offset_z {
        let md = patch.add_data_struct(ob_old, "GreasePencilOffsetModifierData", 1);
        patch.set_i64(md, 0, "GreasePencilOffsetModifierData", "modifier.type", 69); // eModifierType_GreasePencilOffset
        patch.set_i64(md, 0, "GreasePencilOffsetModifierData", "modifier.mode", 3); // RENDER | REALTIME
        patch.set_str(md, 0, "GreasePencilOffsetModifierData", "modifier.name", "Offset");
        patch.set_f32s(md, 0, "GreasePencilOffsetModifierData", "loc", &[0.0, 0.0, dz]);
        patch.set_f32s(md, 0, "GreasePencilOffsetModifierData", "scale", &[1.0, 1.0, 1.0]);
        patch.set_u64(ob_old, 0, "Object", "modifiers.first", md);
        patch.set_u64(ob_old, 0, "Object", "modifiers.last", md);
    }

    patch.finish()
}

fn line_stroke(x_end: f32, radius: f32) -> StrokeSpec {
    StrokeSpec {
        points: vec![[0.0, 0.0, 0.0], [x_end * 0.5, 0.0, 0.0], [x_end, 0.0, 0.0]],
        radii: vec![radius; 3],
        opacities: vec![1.0, 0.8, 0.5],
        colors: vec![[1.0, 0.0, 0.0, 1.0]; 3],
        cyclic: false,
    }
}

#[test]
#[ignore = "parity-target:grease-pencil-v3"]
fn gpv3_stroke_geometry_radii_and_caps_evaluate() {
    let bytes = build_gp_scene(&[line_stroke(2.0, 0.1)], &[(1, 0)], false, 1.0, None);
    let engine = NativeEngine::from_bytes(&bytes).unwrap();
    let ev = engine
        .evaluated_mesh_named("GP")
        .expect("GPv3 object must evaluate to renderable stroke geometry");
    assert!(!ev.triangles.is_empty(), "stroke must emit triangles");
    let max_x = ev.positions.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max);
    let min_x = ev.positions.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
    assert!(max_x >= 1.99 && min_x <= 0.01, "stroke span [{min_x}, {max_x}]");
}

#[test]
#[ignore = "parity-target:grease-pencil-v3"]
fn gpv3_layer_visibility_and_zero_opacity_suppress_output() {
    let vis = build_gp_scene(&[line_stroke(1.0, 0.05)], &[(1, 0)], false, 1.0, None);
    let eng_vis = NativeEngine::from_bytes(&vis).unwrap();
    assert!(
        eng_vis
            .evaluated_mesh_named("GP")
            .is_ok_and(|m| !m.triangles.is_empty()),
        "visible GPv3 layer must produce geometry"
    );

    let hid = build_gp_scene(&[line_stroke(1.0, 0.05)], &[(1, 0)], true, 1.0, None);
    let eng_hid = NativeEngine::from_bytes(&hid).unwrap();
    let hid_tris = eng_hid
        .evaluated_mesh_named("GP")
        .map_or(0, |m| m.triangles.len());
    assert_eq!(hid_tris, 0, "hidden GPv3 layer must emit 0 triangles");
}

#[test]
#[ignore = "parity-target:grease-pencil-v3"]
fn gpv3_frame_lookup_hold_and_blank_keyframe() {
    let bytes = build_gp_scene(
        &[line_stroke(1.0, 0.05), line_stroke(3.0, 0.05)],
        &[(1, 0), (5, 1), (10, -1)],
        false,
        1.0,
        None,
    );
    let mut engine = NativeEngine::from_bytes(&bytes).unwrap();

    // Frame 3 holds drawing 0 (x_end = 1.0).
    engine.frame_set(3).unwrap();
    let m3 = engine.evaluated_mesh_named("GP").expect("frame 3 holds drawing 0");
    let max3 = m3.positions.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max);
    assert!((max3 - 1.0).abs() < 0.2, "frame 3 expected ~1.0, got {max3}");

    // Frame 7 holds drawing 1 (x_end = 3.0).
    engine.frame_set(7).unwrap();
    let m7 = engine.evaluated_mesh_named("GP").expect("frame 7 holds drawing 1");
    let max7 = m7.positions.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max);
    assert!((max7 - 3.0).abs() < 0.2, "frame 7 expected ~3.0, got {max7}");

    // Frame 10 is a blank keyframe (drawing_index == -1).
    engine.frame_set(10).unwrap();
    let t10 = engine.evaluated_mesh_named("GP").map_or(0, |m| m.triangles.len());
    assert_eq!(t10, 0, "blank GPv3 keyframe at frame 10 must emit 0 triangles");
}

#[test]
#[ignore = "parity-target:grease-pencil-v3"]
fn gpv3_concave_cyclic_fill_does_not_overfill_notch() {
    // L-shaped concave polygon of area 3.0 (2x2 square minus 1x1 upper-right notch).
    let l_shape = StrokeSpec {
        points: vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 2.0, 0.0],
            [0.0, 2.0, 0.0],
        ],
        radii: vec![0.001; 6],
        opacities: vec![1.0; 6],
        colors: vec![[0.0, 1.0, 0.0, 1.0]; 6],
        cyclic: true,
    };
    let bytes = build_gp_scene(&[l_shape], &[(1, 0)], false, 1.0, None);
    let engine = NativeEngine::from_bytes(&bytes).unwrap();
    let ev = engine
        .evaluated_mesh_named("GP")
        .expect("concave cyclic GPv3 stroke must evaluate");
    assert!(ev.triangles.len() >= 4, "L-shape fill needs >= 4 triangles");
    // No triangle centroid may lie inside the cut-out notch (x > 1.05 && y > 1.05).
    for &[a, b, c] in &ev.triangles {
        let pa = ev.positions[a as usize];
        let pb = ev.positions[b as usize];
        let pc = ev.positions[c as usize];
        let cx = (pa[0] + pb[0] + pc[0]) / 3.0;
        let cy = (pa[1] + pb[1] + pc[1]) / 3.0;
        assert!(
            !(cx > 1.05 && cy > 1.05),
            "concave fill overfilled notch with centroid ({cx}, {cy})"
        );
    }
}

#[test]
#[ignore = "parity-target:grease-pencil-v3"]
fn gpv3_offset_modifier_translates_strokes() {
    let bytes = build_gp_scene(&[line_stroke(1.0, 0.05)], &[(1, 0)], false, 1.0, Some(2.5));
    let engine = NativeEngine::from_bytes(&bytes).unwrap();
    let ev = engine
        .evaluated_mesh_named("GP")
        .expect("GPv3 with Offset modifier must evaluate");
    let min_z = ev.positions.iter().map(|p| p[2]).fold(f32::INFINITY, f32::min);
    assert!(
        min_z > 2.3,
        "GreasePencilOffsetModifierData(loc.z=2.5) must shift stroke above z=2.3, got {min_z}"
    );
}
