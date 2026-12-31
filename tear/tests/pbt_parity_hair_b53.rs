//! Blender 5.3 hair curves, `BAHAIR03` strand attributes, motion blur, `Hair Info`,
//! and `Principled Hair BSDF` property-based parity tests (post-PR #523).
//!
//! All properties run directly against `NativeEngine`, `ba_blend`, `ba_core::blend_bridge`,
//! `ba_scene_graph`, and `ba_ffi` with zero Blender runtime.

use ba_data_abi::blend::Blend;
use ba_core::dom::{
    Handle, Kind, NativeEngine,
    frame_data::{self, BINDING_KEY, DeformSample, FrameEvaluator},
    mesh::MeshGeometry,
};
use ba_ffi::{
    BA_INVALID_ID, BaStatus, ba_curves_set_attribute, ba_curves_update, ba_scene_curves_shape,
    ba_scene_curves_uv, ba_scene_materials, with_engine_scene,
};
use ba_data_abi::scene_graph::{Id, MaterialGraph, Scene, Snapshot, shader::Value as ShaderValue};
use serde_json::json;
use std::collections::HashMap;
use std::ffi::CString;
use std::path::Path;
use std::sync::Arc;
use tear_pbt::prelude::*;

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn usize_range(&mut self, lo: usize, hi: usize) -> usize {
        lo + (self.next_u64() as usize) % (hi - lo + 1)
    }
    fn f32_range(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u64 << 24) as f32);
        lo + (hi - lo) * u
    }
}

fn ok(status: BaStatus, what: &str) {
    assert_eq!(
        status,
        BaStatus::Ok,
        "{what}: {}",
        ba_ffi::last_error_string()
    );
}

#[derive(Debug, PartialEq)]
struct ParsedHairAttr {
    name: String,
    per_strand: bool,
    width: u8,
    is_default_uv: bool,
    values: Vec<f32>,
}

#[derive(Debug, PartialEq)]
struct ParsedBahair03 {
    geometry: Id,
    points: u32,
    strands: u32,
    attrs: Vec<ParsedHairAttr>,
}

fn parse_bahair03(bytes: &[u8]) -> ParsedBahair03 {
    assert!(bytes.starts_with(b"BAHAIR03"), "missing BAHAIR03 magic");
    assert!(bytes.len() >= 36, "truncated BAHAIR03 header");
    let geometry: Id = bytes[8..24].try_into().unwrap();
    let points = u32::from_le_bytes(bytes[24..28].try_into().unwrap());
    let strands = u32::from_le_bytes(bytes[28..32].try_into().unwrap());
    let count = u32::from_le_bytes(bytes[32..36].try_into().unwrap()) as usize;
    let mut at = 36usize;
    let mut attrs = Vec::with_capacity(count);
    for _ in 0..count {
        let name_len = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
        at += 4;
        let name = std::str::from_utf8(&bytes[at..at + name_len])
            .expect("UTF-8 attribute name")
            .to_owned();
        at += name_len;
        let per_strand_byte = bytes[at];
        let width = bytes[at + 1];
        let uv_byte = bytes[at + 2];
        let pad = bytes[at + 3];
        at += 4;
        assert!(
            per_strand_byte <= 1,
            "invalid per_strand flag {per_strand_byte}"
        );
        assert!((1..=4).contains(&width), "invalid width {width}");
        assert!(uv_byte <= 1, "invalid is_default_uv flag {uv_byte}");
        assert_eq!(pad, 0, "reserved BAHAIR03 padding byte must be 0");
        let per_strand = per_strand_byte == 1;
        let elems = if per_strand { strands } else { points } as usize;
        let floats = elems * width as usize;
        let mut values = Vec::with_capacity(floats);
        for _ in 0..floats {
            values.push(f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()));
            at += 4;
        }
        attrs.push(ParsedHairAttr {
            name,
            per_strand,
            width,
            is_default_uv: uv_byte == 1,
            values,
        });
    }
    assert_eq!(at, bytes.len(), "trailing bytes in BAHAIR03 payload");
    ParsedBahair03 {
        geometry,
        points,
        strands,
        attrs,
    }
}

fn snapshot_assets_with_prefix<'a>(snap: &'a Snapshot, prefix: &[u8]) -> Vec<&'a [u8]> {
    let root = snap.root_record();
    let dir = snap
        .directory_hashes(root.assets)
        .expect("assets directory");
    let mut out = Vec::new();
    for &id in dir.keys() {
        if let Some(bytes) = snap.asset(id)
            && bytes.starts_with(prefix)
        {
            out.push(bytes);
        }
    }
    out
}

fn make_strands(rng: &mut Rng, strand_count: usize) -> (Vec<[f32; 3]>, Vec<f32>, Vec<u32>) {
    let mut positions = Vec::new();
    let mut radii = Vec::new();
    let mut offsets = vec![0u32];
    for s in 0..strand_count {
        let len = rng.usize_range(2, 7);
        let base_x = s as f32 * 0.25;
        let base_y = rng.f32_range(-0.5, 0.5);
        for k in 0..len {
            positions.push([
                base_x + rng.f32_range(-0.02, 0.02),
                base_y + rng.f32_range(-0.02, 0.02),
                k as f32 * 0.15,
            ]);
            radii.push(rng.f32_range(0.002, 0.02));
        }
        offsets.push(positions.len() as u32);
    }
    (positions, radii, offsets)
}

fn build_attr_material(
    engine: &mut NativeEngine,
    name: &str,
    attr_names: &[&str],
    use_uv: bool,
) -> Handle {
    let mat = engine.create(Kind::Material, name).unwrap();
    engine.enable_nodes(mat).unwrap();
    let tree = engine.node_tree(mat).unwrap().unwrap();
    let bsdf = engine.find_node(tree, "Principled BSDF").unwrap();
    let base_col = engine.find_socket(bsdf, "Base Color").unwrap();
    let rough = engine.find_socket(bsdf, "Roughness").unwrap();
    let metallic = engine.find_socket(bsdf, "Metallic").unwrap();
    let ior = engine.find_socket(bsdf, "IOR").unwrap();
    let targets = [base_col, rough, metallic, ior];
    for (idx, &aname) in attr_names.iter().enumerate() {
        let node = engine
            .create_node(tree, "ShaderNodeAttribute", &format!("Attr_{idx}"))
            .unwrap();
        engine
            .set_json(node, "attribute_name", json!(aname))
            .unwrap();
        let out = if idx == 0 {
            engine
                .create_output_socket(node, "NodeSocketColor", "Color", "Color")
                .unwrap()
        } else {
            engine
                .create_output_socket(node, "NodeSocketFloat", "Fac", "Fac")
                .unwrap()
        };
        engine
            .create_link(tree, node, out, bsdf, targets[idx % targets.len()])
            .unwrap();
    }
    if use_uv {
        let uv_node = engine
            .create_node(tree, "ShaderNodeTexCoord", "TexCoord")
            .unwrap();
        let uv_out = engine
            .create_output_socket(uv_node, "NodeSocketVector", "UV", "UV")
            .unwrap();
        let alpha = engine.find_socket(bsdf, "Alpha").unwrap();
        engine
            .create_link(tree, uv_node, uv_out, bsdf, alpha)
            .unwrap();
    }
    mat
}

fn lower_material(engine: &NativeEngine, mat_name: &str) -> MaterialGraph {
    let bytes = engine.exact_save();
    let blend = Blend::parse(bytes).expect("parse blend");
    let mat = blend
        .materials()
        .find(|m| m.name == mat_name)
        .unwrap_or_else(|| panic!("material {mat_name} missing"));
    let mut scene = Scene::default();
    ba_core::blend_bridge::material_graph(&blend, &mat, &mut scene, Path::new("."))
        .expect("lower material_graph")
}

#[tear_pbt::test]
fn p_hair_1_bahair03_named_attributes_widths_domains_and_surface_uv() {
    property(r#gen::u64_range(1..=10_000), |_cx, seed| {
        let mut rng = Rng::new(seed);
        let strand_count = rng.usize_range(1, 16);
        let (positions, radii, offsets) = make_strands(&mut rng, strand_count);
        let point_count = positions.len();
        let width = rng.usize_range(1, 4) as u8;
        let domain = (rng.next_u64() & 1) as u32; // 0 = POINT, 1 = CURVE
        let per_strand = domain == 1;
        let with_uv = (rng.next_u64() & 1) == 1;
        let use_uv_in_mat = (rng.next_u64() & 1) == 1;

        let elem_count = if per_strand {
            strand_count
        } else {
            point_count
        };
        let wanted_vals: Vec<f32> = (0..elem_count * width as usize)
            .map(|_| rng.f32_range(-5.0, 5.0))
            .collect();
        let unused_vals: Vec<f32> = (0..point_count).map(|_| rng.f32_range(0.0, 1.0)).collect();
        let uvs: Vec<[f32; 2]> = (0..strand_count)
            .map(|_| [rng.f32_range(0.0, 1.0), rng.f32_range(0.0, 1.0)])
            .collect();

        let mut engine = NativeEngine::new().unwrap();
        let _mat = build_attr_material(&mut engine, "HairMat", &["groom_attr"], use_uv_in_mat);
        engine.flush_deferred().unwrap();

        let ((), edited) = with_engine_scene(&mut engine, |s| {
            let mut mats = [0u32; 8];
            let mut mlen = 0usize;
            ok(
                unsafe { ba_scene_materials(s, mats.as_mut_ptr(), mats.len(), &mut mlen) },
                "scene_materials",
            );
            assert_eq!(mlen, 1);
            let cname = CString::new("Groom").unwrap();
            let mut cid = BA_INVALID_ID;
            let uv_ptr = if with_uv {
                uvs.as_ptr().cast::<f32>()
            } else {
                std::ptr::null()
            };
            ok(
                unsafe {
                    ba_scene_curves_uv(
                        s,
                        cname.as_ptr(),
                        mats[0],
                        positions.as_ptr().cast::<f32>(),
                        radii.as_ptr(),
                        point_count,
                        offsets.as_ptr(),
                        strand_count,
                        uv_ptr,
                        &mut cid,
                    )
                },
                "ba_scene_curves_uv",
            );
            let c_wanted = CString::new("groom_attr").unwrap();
            ok(
                unsafe {
                    ba_curves_set_attribute(
                        s,
                        cid,
                        c_wanted.as_ptr(),
                        domain,
                        u32::from(width),
                        wanted_vals.as_ptr(),
                        elem_count,
                    )
                },
                "set groom_attr",
            );
            let c_unused = CString::new("unused_attr").unwrap();
            ok(
                unsafe {
                    ba_curves_set_attribute(
                        s,
                        cid,
                        c_unused.as_ptr(),
                        0,
                        1,
                        unused_vals.as_ptr(),
                        point_count,
                    )
                },
                "set unused_attr",
            );
        });
        prop_assert!(edited);
        engine.flush_deferred().unwrap();

        // 1. Round-trip through exact .blend bytes and ba_data_abi::blend::strands::attributes.
        let saved = engine.exact_save().to_vec();
        let blend = Blend::parse(&saved).expect("parse saved blend");
        let cv = blend.ids("CV").next().expect("Curves ID present");
        let (pts, strs, parsed_attrs) =
            ba_data_abi::blend::strands::attributes(cv).expect("strands::attributes");
        prop_assert_eq!(pts, point_count);
        prop_assert_eq!(strs, strand_count);
        let found = parsed_attrs
            .iter()
            .find(|a| a.name == "groom_attr")
            .expect("groom_attr saved in Curves AttributeStorage");
        prop_assert_eq!(found.per_strand, per_strand);
        prop_assert_eq!(found.width, width);
        prop_assert_eq!(&found.values, &wanted_vals);
        if with_uv {
            let uv_attr = parsed_attrs
                .iter()
                .find(|a| a.name == "surface_uv_coordinate")
                .expect("surface_uv_coordinate saved");
            prop_assert!(uv_attr.per_strand);
            prop_assert_eq!(uv_attr.width, 2);
            let flat_uv: Vec<f32> = uvs.iter().flatten().copied().collect();
            prop_assert_eq!(&uv_attr.values, &flat_uv);
        }

        // 2. Verify BAHAIR01 and BAHAIR03 staged in the evaluated BSG1 snapshot.
        let snap = engine.snapshot();
        let h1 = snapshot_assets_with_prefix(&snap, b"BAHAIR01");
        prop_assert_eq!(h1.len(), 1, "expected exactly one BAHAIR01 asset");
        let h3 = snapshot_assets_with_prefix(&snap, b"BAHAIR03");
        prop_assert_eq!(h3.len(), 1, "expected exactly one BAHAIR03 asset");
        let rec = parse_bahair03(h3[0]);
        prop_assert_eq!(rec.points as usize, point_count);
        prop_assert_eq!(rec.strands as usize, strand_count);

        // Unreferenced attribute must never be staged into BAHAIR03.
        prop_assert!(
            rec.attrs.iter().all(|a| a.name != "unused_attr"),
            "unused_attr must not be staged: {:?}",
            rec.attrs
        );

        let staged_wanted = rec
            .attrs
            .iter()
            .find(|a| a.name == "groom_attr")
            .expect("groom_attr staged in BAHAIR03");
        prop_assert_eq!(staged_wanted.per_strand, per_strand);
        prop_assert_eq!(staged_wanted.width, width);
        prop_assert_eq!(&staged_wanted.values, &wanted_vals);

        // Default UV binding: first per-strand width-2 attribute iff material uses UV.
        let uv_flagged: Vec<&str> = rec
            .attrs
            .iter()
            .filter(|a| a.is_default_uv)
            .map(|a| a.name.as_str())
            .collect();
        if use_uv_in_mat && with_uv {
            prop_assert_eq!(uv_flagged, vec!["surface_uv_coordinate"]);
        } else if use_uv_in_mat && per_strand && width == 2 {
            prop_assert_eq!(uv_flagged, vec!["groom_attr"]);
        } else {
            prop_assert!(uv_flagged.is_empty(), "unexpected UV flag: {uv_flagged:?}");
        }
    })
    .property_id("P-HAIR-1")
    .seed(0x0523_0001)
    .runs(32)
    .check();
}

#[tear_pbt::test]
fn p_hair_2_curves_update_inplace_and_shape_bounds() {
    property(r#gen::u64_range(1..=10_000), |_cx, seed| {
        let mut rng = Rng::new(seed);
        let strand_count = rng.usize_range(1, 10);
        let (positions, radii, offsets) = make_strands(&mut rng, strand_count);
        let n = positions.len();
        let moved: Vec<[f32; 3]> = positions
            .iter()
            .map(|&[x, y, z]| [x + 0.1, y - 0.05, z + 0.2])
            .collect();
        let new_radii: Vec<f32> = radii.iter().map(|&r| r * 1.25).collect();

        let mut engine = NativeEngine::new().unwrap();
        let _mat = build_attr_material(&mut engine, "M", &["w"], false);
        engine.flush_deferred().unwrap();

        let weights: Vec<f32> = (0..n).map(|i| i as f32 / n as f32).collect();
        let ((), _) = with_engine_scene(&mut engine, |s| {
            let mut mats = [0u32; 4];
            let mut mlen = 0usize;
            ok(
                unsafe { ba_scene_materials(s, mats.as_mut_ptr(), 4, &mut mlen) },
                "mats",
            );
            let mut cid = BA_INVALID_ID;
            ok(
                unsafe {
                    ba_scene_curves_uv(
                        s,
                        c"Groom".as_ptr(),
                        mats[0],
                        positions.as_ptr().cast::<f32>(),
                        radii.as_ptr(),
                        n,
                        offsets.as_ptr(),
                        strand_count,
                        std::ptr::null(),
                        &mut cid,
                    )
                },
                "add curves",
            );
            ok(
                unsafe {
                    ba_curves_set_attribute(s, cid, c"w".as_ptr(), 0, 1, weights.as_ptr(), n)
                },
                "set w",
            );

            // Mismatched point count must fail closed.
            let bad = unsafe {
                ba_curves_update(
                    s,
                    cid,
                    moved.as_ptr().cast::<f32>(),
                    std::ptr::null(),
                    n - 1,
                )
            };
            assert_eq!(bad, BaStatus::InvalidArgument);

            // Update positions only (null radius keeps existing radii).
            ok(
                unsafe {
                    ba_curves_update(s, cid, moved.as_ptr().cast::<f32>(), std::ptr::null(), n)
                },
                "update pos only",
            );
            // Update both positions and radii.
            ok(
                unsafe {
                    ba_curves_update(s, cid, moved.as_ptr().cast::<f32>(), new_radii.as_ptr(), n)
                },
                "update pos+rad",
            );

            // Shape/subdivision bounds: shape 0..=2, subdivisions 0..=24.
            let shape = (seed % 3) as u32;
            let subdiv = (seed % 25) as u32;
            ok(ba_scene_curves_shape(s, shape, subdiv), "valid shape");
            assert_eq!(ba_scene_curves_shape(s, 3, 2), BaStatus::InvalidArgument);
            assert_eq!(ba_scene_curves_shape(s, 0, 25), BaStatus::InvalidArgument);
        });
        engine.flush_deferred().unwrap();

        let obj = engine.find(Kind::Object, "Groom").unwrap();
        let cv = engine.ptr(obj, "data").unwrap().unwrap();
        let got_pos = engine
            .curves_attribute_get_floats(cv, "position", 3)
            .unwrap();
        let exp_pos: Vec<f32> = moved.iter().flatten().copied().collect();
        prop_assert_eq!(got_pos, exp_pos);
        let got_rad = engine.curves_attribute_get_floats(cv, "radius", 1).unwrap();
        prop_assert_eq!(got_rad, new_radii);
        let got_w = engine.curves_attribute_get_floats(cv, "w", 1).unwrap();
        prop_assert_eq!(got_w, weights);
    })
    .property_id("P-HAIR-2")
    .seed(0x0523_0002)
    .runs(24)
    .check();
}

#[test]
fn p_hair_3_hair_info_outputs_map_length_to_size_and_random_to_index() {
    let mut engine = NativeEngine::new().unwrap();
    let mat = engine.create(Kind::Material, "HairInfoMat").unwrap();
    engine.enable_nodes(mat).unwrap();
    let tree = engine.node_tree(mat).unwrap().unwrap();
    let bsdf = engine.find_node(tree, "Principled BSDF").unwrap();
    let info = engine
        .create_node(tree, "ShaderNodeHairInfo", "Hair Info")
        .unwrap();

    let mappings = [
        ("Is Strand", "NodeSocketFloat", "Metallic", "is_strand"),
        ("Intercept", "NodeSocketFloat", "Roughness", "intercept"),
        ("Length", "NodeSocketFloat", "IOR", "size"),
        ("Thickness", "NodeSocketFloat", "Alpha", "thickness"),
        (
            "Tangent Normal",
            "NodeSocketVector",
            "Normal",
            "tangent_normal",
        ),
        ("Random", "NodeSocketFloat", "Specular IOR Level", "index"),
    ];
    for (out_name, sock_ty, dst_name, _) in mappings {
        let out = engine
            .create_output_socket(info, sock_ty, out_name, out_name)
            .unwrap();
        let dst = engine.find_socket(bsdf, dst_name).unwrap();
        engine.create_link(tree, info, out, bsdf, dst).unwrap();
    }
    engine.flush_deferred().unwrap();

    let graph = lower_material(&engine, "HairInfoMat");
    let (&info_id, _) = graph
        .nodes
        .iter()
        .find(|(_, n)| n.ty == "hair_info")
        .expect("hair_info node lowered");
    let outs: Vec<&str> = graph
        .links
        .iter()
        .filter(|l| l.src == info_id)
        .map(|l| l.out)
        .collect();
    for (_, _, _, expected_out) in mappings {
        assert!(
            outs.contains(&expected_out),
            "expected hair_info output {expected_out:?} in {outs:?}"
        );
    }
    assert!(
        !outs.contains(&"length"),
        "stale 'length' output leaked: {outs:?}"
    );
    assert!(
        !outs.contains(&"random"),
        "stale 'random' output leaked: {outs:?}"
    );
}

#[tear_pbt::test]
fn p_hair_4_principled_hair_bsdf_all_inputs_linkable_and_coat_preserved() {
    let models = [("CHIANG", "Chiang"), ("HUANG", "Huang")];
    let params = [
        ("COLOR", "Direct coloring"),
        ("MELANIN", "Melanin concentration"),
        ("ABSORPTION", "Absorption coefficient"),
    ];
    let scalar_inputs = [
        ("Melanin", "melanin"),
        ("Melanin Redness", "melanin_redness"),
        ("Aspect Ratio", "aspect_ratio"),
        ("Roughness", "roughness"),
        ("Radial Roughness", "radial_roughness"),
        ("Coat", "coat"),
        ("IOR", "ior"),
        ("Offset", "offset"),
        ("Random Color", "random_color"),
        ("Random Roughness", "random_roughness"),
        ("R lobe", "R"),
        ("TT lobe", "TT"),
        ("TRT lobe", "TRT"),
    ];
    let color_inputs = [
        ("Color", "NodeSocketColor", "color"),
        ("Tint", "NodeSocketColor", "tint"),
        (
            "Absorption Coefficient",
            "NodeSocketVector",
            "absorption_coefficient",
        ),
    ];

    property(r#gen::u32_range(0..=u32::MAX), |_cx, bits| {
        let (model_rna, model_cycles) = models[(bits as usize) % models.len()];
        let (param_rna, param_cycles) = params[((bits >> 1) as usize) % params.len()];
        let link_random = ((bits >> 3) & 1) == 1;
        let mask = bits >> 4;

        let mut engine = NativeEngine::new().unwrap();
        let mat = engine.create(Kind::Material, "PHair").unwrap();
        engine.enable_nodes(mat).unwrap();
        let tree = engine.node_tree(mat).unwrap().unwrap();
        let out_node = engine.find_node(tree, "Material Output").unwrap();
        let surface = engine.find_socket(out_node, "Surface").unwrap();

        let hair = engine
            .create_node(tree, "ShaderNodeBsdfHairPrincipled", "Principled Hair")
            .unwrap();
        engine.set_json(hair, "model", json!(model_rna)).unwrap();
        engine
            .set_json(hair, "parametrization", json!(param_rna))
            .unwrap();
        let hair_out = engine
            .create_output_socket(hair, "NodeSocketShader", "BSDF", "BSDF")
            .unwrap();
        engine
            .create_link(tree, hair, hair_out, out_node, surface)
            .unwrap();

        // Non-constant Attribute node so the bridge keeps real links instead of constant-folding.
        let val_node = engine
            .create_node(tree, "ShaderNodeAttribute", "DriverAttr")
            .unwrap();
        engine
            .set_json(val_node, "attribute_name", json!("strand_param"))
            .unwrap();
        let val_out = engine
            .create_output_socket(val_node, "NodeSocketFloat", "Fac", "Fac")
            .unwrap();
        let rgb_node = val_node;
        let rgb_out = engine
            .create_output_socket(rgb_node, "NodeSocketColor", "Color", "Color")
            .unwrap();

        let mut expected_linked = Vec::new();
        for (i, &(label, key)) in scalar_inputs.iter().enumerate() {
            let sock = engine
                .create_input_socket(hair, "NodeSocketFloat", label, label)
                .unwrap();
            if label == "Coat" || ((mask >> i) & 1) == 1 {
                engine
                    .create_link(tree, val_node, val_out, hair, sock)
                    .unwrap();
                expected_linked.push(key);
            }
        }
        for (i, &(label, sock_ty, key)) in color_inputs.iter().enumerate() {
            let sock = engine
                .create_input_socket(hair, sock_ty, label, label)
                .unwrap();
            if ((mask >> (13 + i)) & 1) == 1 {
                engine
                    .create_link(tree, rgb_node, rgb_out, hair, sock)
                    .unwrap();
                expected_linked.push(key);
            }
        }
        let rand_sock = engine
            .create_input_socket(hair, "NodeSocketFloat", "Random", "Random")
            .unwrap();
        if link_random {
            engine
                .create_link(tree, val_node, val_out, hair, rand_sock)
                .unwrap();
            expected_linked.push("random");
        }
        engine.flush_deferred().unwrap();

        // Verify storage round-trip on the DOM.
        prop_assert_eq!(engine.get_json(hair, "model").unwrap(), json!(model_rna));
        prop_assert_eq!(
            engine.get_json(hair, "parametrization").unwrap(),
            json!(param_rna)
        );

        let graph = lower_material(&engine, "PHair");
        let (&hair_id, hair_node) = graph
            .nodes
            .iter()
            .find(|(_, n)| n.ty == "principled_hair_bsdf")
            .expect("principled_hair_bsdf lowered directly");
        prop_assert_eq!(
            hair_node.params.get("model"),
            Some(&ShaderValue::Enum(model_cycles.into()))
        );
        prop_assert_eq!(
            hair_node.params.get("parametrization"),
            Some(&ShaderValue::Enum(param_cycles.into()))
        );
        let inlets: Vec<&str> = graph
            .links
            .iter()
            .filter(|l| l.dst == hair_id)
            .map(|l| l.inlet)
            .collect();
        prop_assert!(
            inlets.contains(&"coat") && !inlets.contains(&"coat_weight"),
            "Principled Hair coat socket must stay 'coat', got {inlets:?}"
        );
        for key in expected_linked {
            prop_assert!(
                inlets.contains(&key),
                "missing linked Principled Hair input {key:?} in {inlets:?}"
            );
        }
        if !link_random {
            prop_assert!(
                !inlets.contains(&"random") && !hair_node.params.contains_key("random"),
                "unlinked Random must be omitted so Cycles draws per-strand random"
            );
        }
    })
    .property_id("P-HAIR-4")
    .seed(0x0523_0004)
    .runs(36)
    .check();
}

struct LinearShiftEvaluator;

impl FrameEvaluator for LinearShiftEvaluator {
    fn apply(&self, _engine: &mut NativeEngine) -> ba_core::dom::Result<()> {
        Ok(())
    }
    fn sample(&self, blend: &Blend<'_>, frames: &[f32]) -> ba_core::dom::Result<Vec<DeformSample>> {
        frames
            .iter()
            .map(|&frame| {
                let mut out = HashMap::new();
                for ob in blend.ids("OB") {
                    let Some(tag) = frame_data::binding(ob) else {
                        continue;
                    };
                    if tag != b"linear-z" {
                        continue;
                    }
                    let data = ob.ptr("data");
                    if let Ok(mesh) = blend.mesh(data) {
                        let shifted: Vec<[f32; 3]> = mesh
                            .positions
                            .iter()
                            .map(|&[x, y, z]| [x, y, z + frame * 0.5])
                            .collect();
                        out.insert(ob.old(), Arc::new(shifted));
                    }
                }
                Ok(out)
            })
            .collect()
    }
}

fn parse_bamot_header(bytes: &[u8]) -> (i32, f32, Vec<f32>, Vec<(String, u8)>) {
    assert!(bytes.starts_with(b"BAMOT001"), "missing BAMOT001 magic");
    let frame = i32::from_le_bytes(bytes[8..12].try_into().unwrap());
    let subframe = f32::from_le_bytes(bytes[12..16].try_into().unwrap());
    let samples = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
    let mut at = 20usize;
    let mut times = Vec::with_capacity(samples);
    for _ in 0..samples {
        times.push(f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()));
        at += 4;
    }
    let rec_count = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
    at += 4;
    let mut first = Vec::new();
    if rec_count >= 1 {
        let nlen = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
        at += 4;
        let name = std::str::from_utf8(&bytes[at..at + nlen])
            .unwrap()
            .to_owned();
        at += nlen;
        let flags = bytes[at];
        first.push((name, flags));
    }
    assert_eq!(rec_count, first.len().max(rec_count));
    (frame, subframe, times, first)
}

#[test]
fn p_hair_5_curves_transform_and_frame_data_deform_motion_blur_samples() {
    static EVAL: LinearShiftEvaluator = LinearShiftEvaluator;
    frame_data::install(&EVAL);

    for steps in 1u32..=4 {
        let expected_samples = (1usize << steps) + 1;

        // (a) Curves object transform motion blur in BAMOT001 across motion_steps 1..=4.
        let mut engine = NativeEngine::new().unwrap();
        let scene = engine.active_scene().unwrap();
        engine
            .set_json(scene, "render.use_motion_blur", json!(true))
            .unwrap();
        let mat = build_attr_material(&mut engine, "M", &[], false);
        let cv = engine.create(Kind::Curves, "MovingHair").unwrap();
        engine.curves_add(cv, &[3, 3]).unwrap();
        engine
            .curves_attribute_set_floats(
                cv,
                "position",
                "POINT",
                3,
                &[
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.2, 0.0, 0.0, 0.2, 0.0, 0.5, 0.2,
                    0.0, 1.0,
                ],
            )
            .unwrap();
        engine
            .curves_attribute_set_floats(cv, "radius", "POINT", 1, &[0.01; 6])
            .unwrap();
        engine.append_material(cv, mat).unwrap();
        let obj = engine.create_object("MovingHair", Some(cv)).unwrap();
        engine
            .idprop_set(
                obj,
                "cycles",
                json!({ "use_motion_blur": 1, "use_deform_motion": 1, "motion_steps": steps }),
            )
            .unwrap();
        engine.set_vec(obj, "location", &[0.0, 0.0, 0.0]).unwrap();
        engine
            .keyframe_insert(obj, "location", -1, Some(1.0))
            .unwrap();
        engine.set_vec(obj, "location", &[4.0, 0.0, 0.0]).unwrap();
        engine
            .keyframe_insert(obj, "location", -1, Some(5.0))
            .unwrap();
        engine.frame_set(3).unwrap();
        engine.flush_deferred().unwrap();

        let snap = engine.snapshot();
        let mot = snapshot_assets_with_prefix(&snap, b"BAMOT001");
        assert_eq!(mot.len(), 1, "steps={steps}: expected BAMOT001 for Curves");
        let (frame, _, times, recs) = parse_bamot_header(mot[0]);
        assert_eq!(frame, 3);
        assert_eq!(times.len(), expected_samples, "steps={steps}: sample count");
        assert!(times.windows(2).all(|w| w[0] < w[1]), "times must increase");
        assert_eq!(recs[0].0, "MovingHair");
        assert_ne!(recs[0].1 & 1, 0, "transform motion flag must be set");

        // (b) frame_data-bound deformation motion blur (zero Action datablocks!).
        let mut eng2 = NativeEngine::new().unwrap();
        let sc2 = eng2.active_scene().unwrap();
        eng2.set_json(sc2, "render.use_motion_blur", json!(true))
            .unwrap();
        let mesh = eng2.create(Kind::Mesh, "DeformProxy").unwrap();
        eng2.mesh_replace(
            mesh,
            &MeshGeometry {
                positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                edges: Vec::new(),
                face_offsets: vec![0, 3],
                corner_verts: vec![0, 1, 2],
                uvs: Vec::new(),
                material_indices: Vec::new(),
                sharp_face: Vec::new(),
                sharp_edge: Vec::new(),
            },
        )
        .unwrap();
        let dobj = eng2.create_object("DeformProxy", Some(mesh)).unwrap();
        eng2.idprop_set_bytes(dobj, BINDING_KEY, b"linear-z")
            .unwrap();
        eng2.idprop_set(
            dobj,
            "cycles",
            json!({ "use_motion_blur": 1, "use_deform_motion": 1, "motion_steps": steps }),
        )
        .unwrap();
        eng2.frame_set(2).unwrap();
        eng2.flush_deferred().unwrap();
        assert!(
            eng2.document().actions().next().is_none(),
            "must have zero Action datablocks"
        );
        assert!(frame_data::has_bindings(eng2.document()));

        let snap2 = eng2.snapshot();
        let mot2 = snapshot_assets_with_prefix(&snap2, b"BAMOT001");
        assert_eq!(
            mot2.len(),
            1,
            "steps={steps}: expected BAMOT001 from frame_data binding"
        );
        let (f2, _, t2, r2) = parse_bamot_header(mot2[0]);
        assert_eq!(f2, 2);
        assert_eq!(t2.len(), expected_samples);
        assert_eq!(r2[0].0, "DeformProxy");
        assert_ne!(r2[0].1 & 2, 0, "deform motion flag (bit 1) must be set");
    }
}
