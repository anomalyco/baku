use super::*;
use crate::native_core_ops::geom::author;
use crate::native_core_ops::testkit::Harness;
use ba_core::dom::Kind;

/// Lints and checks that the call only read the scene.
fn lint(h: &mut Harness, params: Value) -> Value {
    let before = h.engine.exact_save().to_vec();
    let frame = h.engine.frame();
    let result = h.ok("scene.lint", params);
    assert!(h.engine.exact_save() == before, "lint changed the document");
    assert_eq!(h.engine.frame(), frame);
    result
}

fn cube(h: &mut Harness, name: &str, half: f32, at: [f64; 3]) {
    author::create_mesh_object(&mut h.engine, name, &author::cube(half), Some(at)).unwrap();
}

/// `scales.len()` unit quads in a row on the ground, each a UV island of its own:
/// `uv` maps a quad's index and a corner's position in the quad to its UV.
fn quads(h: &mut Harness, name: &str, count: usize, uv: impl Fn(usize, [f32; 2]) -> [f32; 2]) {
    let corners = [[0., 0.], [1., 0.], [1., 1.], [0., 1.]];
    let mut positions = vec![];
    let mut faces = vec![];
    let mut uvs = vec![];
    for i in 0..count {
        let base = positions.len() as u32;
        faces.push((base..base + 4).collect::<Vec<_>>());
        for corner in corners {
            positions.push([corner[0] + 2. * i as f32, corner[1], 0.]);
            uvs.push(uv(i, corner));
        }
    }
    let mut geometry = author::from_polygons(&positions, &faces);
    geometry.uvs = uvs;
    author::create_mesh_object(&mut h.engine, name, &geometry, None).unwrap();
}

/// Puts the camera where it sees three sides of what stands at the origin.
fn look_down_the_diagonal(h: &mut Harness) {
    author::set_transform(
        &mut h.engine,
        "Camera",
        Some([7.36, -6.93, 4.96]),
        Some([1.1093, 0., 0.8149]),
        None,
    )
    .unwrap();
}

fn kinds(result: &Value) -> Vec<&str> {
    result["findings"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["kind"].as_str().unwrap())
        .collect()
}

fn only<'a>(result: &'a Value, kind: &str) -> &'a Value {
    let rows: Vec<_> = result["findings"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|row| row["kind"] == kind)
        .collect();
    assert_eq!(rows.len(), 1, "{kind} rows in {result:#}");
    rows[0]
}

#[test]
fn a_clean_scene_has_no_findings() {
    let mut h = Harness::factory();
    for params in [
        json!({}),
        json!({"rig": true}),
        json!({"include_static": true}),
    ] {
        assert_eq!(
            lint(&mut h, params),
            json!({"ok":true,"errors":0,"warnings":0,"frames":[1],"findings":[]})
        );
    }
}

#[test]
fn crossing_solids_are_one_clipping_error() {
    let mut h = Harness::empty();
    cube(&mut h, "A", 1., [0., 0., 0.]);
    cube(&mut h, "B", 1., [1.5, 0.25, 0.25]);
    let result = lint(&mut h, json!({"include_static": true}));
    assert_eq!(
        (result["errors"].clone(), result["warnings"].clone()),
        (json!(1), json!(0))
    );
    let row = only(&result, "clipping");
    assert_eq!(row["objects"], json!(["A", "B"]));
    assert_eq!(row["severity"], "error");
    assert_eq!(row["motion"], "static");
    assert_eq!(row["frames_affected"], 1);
    assert!(row["intersecting_tris"].as_u64().unwrap() >= 8, "{row:#}");
    // B's corner reaches half a unit into A; both have vertices inside the other.
    assert_eq!(row["depth_mm"]["max"], 500.);
    assert_eq!(
        (row["a_in_b"].clone(), row["b_in_a"].clone()),
        (json!(true), json!(true))
    );
    // The seam runs over three faces of A: 3.5, 2.25 and 2.25 units.
    assert!(
        (row["outline_mm"].as_f64().unwrap() - 8000.).abs() < 1e-3,
        "{row:#}"
    );
    // No camera: nothing to place the finding in.
    assert!(row.get("visible").is_none() && row.get("bbox_px").is_none());

    // A pose that nothing moves is not searched for static pairs unless asked.
    assert!(kinds(&lint(&mut h, json!({}))).is_empty());
    // Only the named meshes are scanned.
    assert!(
        kinds(&lint(
            &mut h,
            json!({"include_static": true, "objects": ["A"]})
        ))
        .is_empty()
    );
    let failing = lint(
        &mut h,
        json!({"include_static": true, "fail_on": "error", "top": 0}),
    );
    assert_eq!(failing["ok"], false);
    assert_eq!(
        (failing["errors"].clone(), failing["findings"].clone()),
        (json!(1), json!([]))
    );
    assert_eq!(
        lint(
            &mut h,
            json!({"include_static": true, "fail_on": "warning"})
        )["ok"],
        false
    );
}

#[test]
fn a_gap_below_the_threshold_warns_with_the_exact_gap() {
    let mut h = Harness::empty();
    cube(&mut h, "A", 1., [0., 0., 0.]);
    cube(&mut h, "B", 1., [2.005, 0., 0.]);
    let result = lint(&mut h, json!({}));
    assert_eq!(
        (result["errors"].clone(), result["warnings"].clone()),
        (json!(0), json!(1))
    );
    let row = only(&result, "near_gap");
    let expected = (f64::from(2.005f32) - 2.) * 1000.;
    assert!(
        (row["gap_mm"].as_f64().unwrap() - expected).abs() < 1e-9,
        "{row:#}"
    );
    assert_eq!(row["objects"], json!(["A", "B"]));
    assert_eq!(
        (row["a"].clone(), row["b"].clone()),
        (json!("A"), json!("B"))
    );
    assert_eq!(row["severity"], "warning");
    assert_eq!(row["closest_a"][0], 1.);
    assert!((row["closest_b"][0].as_f64().unwrap() - 1.005).abs() < 1e-6);
    let message = row["message"].as_str().unwrap();
    assert!(message.contains("\"A\"") && message.contains("\"B\"") && message.contains("5.000 mm"));
    assert!(row["fix_hint"].as_str().unwrap().contains("10.000 mm"));
    assert_eq!(lint(&mut h, json!({"fail_on": "warning"}))["ok"], false);
    assert_eq!(lint(&mut h, json!({"fail_on": "error"}))["ok"], true);
    // The threshold is inclusive, and zero turns the check off.
    assert_eq!(
        kinds(&lint(&mut h, json!({"near_gap_mm": 5.1}))),
        ["near_gap"]
    );
    assert!(kinds(&lint(&mut h, json!({"near_gap_mm": 4.9}))).is_empty());
    assert!(kinds(&lint(&mut h, json!({"near_gap_mm": 0}))).is_empty());
}

#[test]
fn distant_touching_and_open_parts_do_not_warn() {
    let mut h = Harness::empty();
    cube(&mut h, "A", 1., [0., 0., 0.]);
    cube(&mut h, "Far", 1., [5., 0., 0.]);
    cube(&mut h, "Touching", 1., [0., 2., 0.]);
    // A box without its lid has no inside, so it has no clearance to speak of.
    let mut open = author::polygons(&author::cube(1.));
    open.pop();
    let positions = author::cube(1.).positions;
    author::create_mesh_object(
        &mut h.engine,
        "Open",
        &author::from_polygons(&positions, &open),
        Some([0., 0., 2.005]),
    )
    .unwrap();
    let result = lint(&mut h, json!({"include_static": true}));
    assert_eq!(result["errors"], 0);
    assert_eq!(result["warnings"], 0);
    // Faces that lie flush are a joint to review, not a defect.
    let seams = result["seams"].as_array().unwrap();
    assert_eq!(seams.len(), 1, "{result:#}");
    assert_eq!(seams[0]["objects"], json!(["A", "Touching"]));
    assert_eq!(
        (seams[0]["kind"].clone(), seams[0]["severity"].clone()),
        (json!("seam"), json!("info"))
    );
    assert_eq!(seams[0]["depth_mm"]["max"], 0.);
}

#[test]
fn an_open_sheet_through_a_solid_clips_by_its_overhang() {
    let mut h = Harness::empty();
    cube(&mut h, "Box", 1., [0., 0., 0.]);
    // A square sheet standing in the box, reaching 0.25 above its lid.
    let sheet = author::from_polygons(
        &[
            [-0.5, 0., 0.],
            [0.5, 0., 0.],
            [0.5, 0., 1.25],
            [-0.5, 0., 1.25],
        ],
        &[vec![0, 1, 2, 3]],
    );
    author::create_mesh_object(&mut h.engine, "Sheet", &sheet, None).unwrap();
    let result = lint(&mut h, json!({"include_static": true}));
    let row = only(&result, "clipping");
    assert_eq!(row["objects"], json!(["Box", "Sheet"]));
    assert_eq!(row["severity"], "error");
    assert!(row["intersecting_tris"].as_u64().unwrap() >= 2);
    assert!(
        (row["outline_mm"].as_f64().unwrap() - 1000.).abs() < 1e-6,
        "{row:#}"
    );
    assert!(row["depth_mm"]["max"].as_f64().unwrap() > 0.5, "{row:#}");
}

#[test]
fn a_solid_inside_another_is_containment() {
    let mut h = Harness::empty();
    cube(&mut h, "Outer", 1., [0., 0., 0.]);
    cube(&mut h, "Inner", 0.25, [0.25, 0., 0.]);
    let result = lint(&mut h, json!({"include_static": true}));
    let row = only(&result, "containment");
    assert_eq!(row["objects"], json!(["Inner", "Outer"]));
    assert_eq!(row["severity"], "error");
    assert_eq!(row["intersecting_tris"], 0);
    assert_eq!(
        (row["a_in_b"].clone(), row["b_in_a"].clone()),
        (json!(true), json!(false))
    );
    // The innermost sample is the inner cube's far face centre, half a unit from Outer's wall.
    assert_eq!(row["depth_mm"]["max"], 1000.);
    // Containment is not a near gap, however thin the wall between them.
    assert!(kinds(&lint(&mut h, json!({"near_gap_mm": 2000}))).is_empty());
}

#[test]
fn allowlisted_pairs_are_not_scanned() {
    let mut h = Harness::empty();
    cube(&mut h, "Hull", 1., [0., 0., 0.]);
    cube(&mut h, "Hull.Brace", 1., [1.5, -0.5, 0.25]);
    cube(&mut h, "Mast", 1., [0., 2.004, 0.]);
    let all = lint(&mut h, json!({"include_static": true}));
    assert_eq!(kinds(&all), ["clipping", "near_gap"], "{all:#}");
    let exact = json!([{"a": "Hull.Brace", "b": "Hull", "reason": "welded"}]);
    assert_eq!(
        kinds(&lint(
            &mut h,
            json!({"include_static": true, "allowlist": exact})
        )),
        ["near_gap"]
    );
    let glob = json!([{"a": "Hull*", "b": "Ma?t", "reason": "rigging"}]);
    assert_eq!(
        kinds(&lint(
            &mut h,
            json!({"include_static": true, "allowlist": glob})
        )),
        ["clipping"]
    );
    for bad in [
        json!([{"a": "Hull", "b": "Hull", "reason": "same"}]),
        json!([{"a": "Hull", "b": "Mast", "reason": "  "}]),
    ] {
        let err = h.err("scene.lint", json!({"allowlist": bad}));
        assert_eq!(err.code, ErrorCode::ValidationError);
        assert!(err.message.contains("Allowlist entries require"));
    }
}

#[test]
fn the_camera_places_and_hides_findings() {
    let mut h = Harness::factory();
    look_down_the_diagonal(&mut h);
    cube(&mut h, "B", 1., [1.5, 0.25, 0.25]);
    let result = lint(&mut h, json!({"include_static": true}));
    let row = only(&result, "clipping");
    assert_eq!(row["objects"], json!(["B", "Cube"]));
    assert_eq!(
        (row["visible"].clone(), row["camera"].clone()),
        (json!(true), json!("Camera"))
    );
    assert_eq!(row["resolution"], json!([1920, 1080]));
    let [x0, y0, x1, y1]: [f64; 4] = serde_json::from_value(row["bbox_px"].clone()).unwrap();
    assert!(
        0. < x0 && x0 < x1 && x1 < 1920. && 0. < y0 && y0 < y1 && y1 < 1080.,
        "{row:#}"
    );

    // Wrapped in a box, the crossing is a static pair nobody sees.
    cube(&mut h, "Crate", 4., [0., 0., 0.]);
    let hidden = lint(
        &mut h,
        json!({"include_static": true, "allowlist": [
            {"a": "Crate", "b": "*", "reason": "packaging"}
        ]}),
    );
    assert!(kinds(&hidden).is_empty(), "{hidden:#}");

    let err = h.err("scene.lint", json!({"camera": "Nope"}));
    assert_eq!(err.code, ErrorCode::NotFound);
    assert_eq!(err.message, "Camera 'Nope' not found");
    assert_eq!(
        h.err("scene.lint", json!({"camera": "Cube"})).code,
        ErrorCode::ValidationError
    );
    let err = h.err("scene.lint", json!({"objects": ["Cube", "Ghost"]}));
    assert_eq!(err.code, ErrorCode::NotFound);
    assert_eq!(err.message, "Object(s) not found: Ghost");
    assert_eq!(err.details.unwrap()["missing"], json!(["Ghost"]));
}

#[test]
fn crops_highlight_visible_findings() {
    let mut h = Harness::factory();
    look_down_the_diagonal(&mut h);
    cube(&mut h, "B", 1., [1.5, 0.25, 0.25]);
    let dir = h.path("crops");
    let result = lint(&mut h, json!({"include_static": true, "crops": dir}));
    let row = only(&result, "clipping");
    let path = row["crop"].as_str().unwrap();
    assert!(path.ends_with("lint-1-0.png"), "{path}");
    let crop = image::open(path).unwrap().into_rgba8();
    assert!(crop.width() > 48 && crop.height() > 48);
    assert!(crop.pixels().any(|p| p.0 == [255, 60, 30, 255]));
}

#[test]
fn stretched_uvs_report_their_ratio() {
    let mut h = Harness::empty();
    quads(&mut h, "Banner", 1, |_, [u, v]| [u * 10., v]);
    let result = lint(&mut h, json!({}));
    assert_eq!(kinds(&result), ["uv_anisotropy"], "{result:#}");
    let row = &result["findings"][0];
    assert_eq!(row["objects"], json!(["Banner"]));
    assert!(
        (row["ratio"].as_f64().unwrap() - 10.).abs() < 1e-9,
        "{row:#}"
    );
    assert_eq!(row["severity"], "error");
    assert_eq!(row["triangle_samples"], 2);
    assert!(row["triangle"].as_u64().unwrap() < 2);
    assert!(row.get("motion").is_none());
    // A mild stretch only warns; none at all is clean.
    let mut h = Harness::empty();
    quads(&mut h, "Banner", 1, |_, [u, v]| [u * 2., v]);
    quads(&mut h, "Tile", 1, |_, uv| uv);
    let result = lint(&mut h, json!({}));
    let row = only(&result, "uv_anisotropy");
    assert_eq!(row["objects"], json!(["Banner"]));
    assert!((row["ratio"].as_f64().unwrap() - 2.).abs() < 1e-9);
    assert_eq!(
        (row["severity"].clone(), result["warnings"].clone()),
        (json!("warning"), json!(1))
    );
}

#[test]
fn mirrored_and_collapsed_islands_are_found() {
    let mut h = Harness::empty();
    quads(&mut h, "Decal", 2, |i, [u, v]| {
        if i == 1 { [1. - u, v] } else { [u, v] }
    });
    let result = lint(&mut h, json!({}));
    let row = only(&result, "uv_flipped");
    assert_eq!(kinds(&result).len(), 1, "{result:#}");
    assert_eq!(row["severity"], "warning");
    assert!(
        (2..4).contains(&row["triangle"].as_u64().unwrap()),
        "{row:#}"
    );
    assert_eq!(row["triangle_samples"], 2);

    let mut h = Harness::empty();
    quads(&mut h, "Blank", 1, |_, _| [0.5, 0.5]);
    let result = lint(&mut h, json!({}));
    assert_eq!(only(&result, "uv_collapsed")["severity"], "error");
    assert_eq!(result["errors"], 1);
}

#[test]
fn texel_density_is_compared_with_the_mesh_median() {
    let mut h = Harness::empty();
    quads(&mut h, "Floor", 4, |i, [u, v]| {
        let scale = if i == 3 { 3. } else { 1. };
        [u * scale, v * scale]
    });
    let result = lint(&mut h, json!({}));
    assert_eq!(kinds(&result), ["uv_density"], "{result:#}");
    let row = &result["findings"][0];
    assert!(
        (row["ratio"].as_f64().unwrap() - 3.).abs() < 1e-9,
        "{row:#}"
    );
    assert_eq!(row["severity"], "error");
    assert!((6..8).contains(&row["triangle"].as_u64().unwrap()));

    // UV kinds can be dropped by code or by profile, with a receipt.
    let quiet = lint(&mut h, json!({"suppress": ["uv_density"]}));
    assert!(kinds(&quiet).is_empty());
    assert_eq!(quiet["errors"], 0);
    assert_eq!(
        (
            quiet["suppressed_count"].clone(),
            quiet["suppressed_codes"].clone()
        ),
        (json!(1), json!(["uv_density"]))
    );
    // Without a material, Floor also counts as a suppressed no_material row.
    let geometry = lint(&mut h, json!({"profile": "geometry_only"}));
    assert!(kinds(&geometry).is_empty());
    assert_eq!(
        geometry["suppressed_codes"],
        json!(["no_material", "uv_density"])
    );
    assert_eq!(geometry["suppressed_count"], 2);
}

/// A material on `object` whose base colour reads an image through the default UV map.
fn texture(h: &mut Harness, object: &str) {
    let e = &mut h.engine;
    let material = e.create(Kind::Material, "Printed").unwrap();
    e.enable_nodes(material).unwrap();
    let tree = e.node_tree(material).unwrap().unwrap();
    let node = e
        .create_node(tree, "ShaderNodeTexImage", "Image Texture")
        .unwrap();
    e.create_input_socket(node, "NodeSocketVector", "Vector", "Vector")
        .unwrap();
    let color = e
        .create_output_socket(node, "NodeSocketColor", "Color", "Color")
        .unwrap();
    let pixels = ba_core::dom::media::ImagePixels::new(2, 2, vec![1.; 16]).unwrap();
    let png = ba_core::dom::media::encode_image_pixels("PNG", &pixels).unwrap();
    let image = e.create_packed_image("Label", "", &png).unwrap();
    e.set_ptr(node, "image", Some(image)).unwrap();
    let bsdf = e.find_node(tree, "Principled BSDF").unwrap();
    let base = e.find_socket(bsdf, "Base Color").unwrap();
    e.create_link(tree, node, color, bsdf, base).unwrap();
    let object = e.find(Kind::Object, object).unwrap();
    e.append_material(object, material).unwrap();
}

#[test]
fn a_textured_mesh_without_uvs_is_an_error() {
    let mut h = Harness::empty();
    cube(&mut h, "Bare", 1., [0., 0., 0.]);
    assert!(kinds(&lint(&mut h, json!({}))).is_empty());
    texture(&mut h, "Bare");
    let result = lint(&mut h, json!({}));
    let row = only(&result, "uv_missing");
    assert_eq!(
        (row["objects"].clone(), row["severity"].clone()),
        (json!(["Bare"]), json!("error"))
    );
    assert_eq!(result["errors"], 1);
    let quiet = lint(&mut h, json!({"profile": "geometry_only"}));
    assert_eq!(quiet["suppressed_codes"], json!(["uv_missing"]));
}

#[test]
fn distortion_only_counts_where_a_texture_reads_the_map() {
    let mut h = Harness::empty();
    quads(&mut h, "Banner", 1, |_, [u, v]| [u * 10., v]);
    // A plain material samples nothing through the stretched map.
    let e = &mut h.engine;
    let plain = e.create(Kind::Material, "Plain").unwrap();
    e.enable_nodes(plain).unwrap();
    let object = e.find(Kind::Object, "Banner").unwrap();
    e.append_material(object, plain).unwrap();
    assert!(kinds(&lint(&mut h, json!({}))).is_empty());
    // A second slot with an image texture puts the map to use; no face uses it yet.
    texture(&mut h, "Banner");
    assert!(kinds(&lint(&mut h, json!({}))).is_empty());
    let mesh = author::mesh_handle(&h.engine, "Banner").unwrap();
    h.engine.set_material_index(mesh, 0, 1).unwrap();
    assert_eq!(kinds(&lint(&mut h, json!({}))), ["uv_anisotropy"]);
}

#[test]
fn a_baseline_reports_only_what_is_new_or_worse() {
    let mut h = Harness::empty();
    cube(&mut h, "A", 1., [0., 0., 0.]);
    cube(&mut h, "B", 1., [1.5, 0., 0.]);
    quads(&mut h, "Banner", 1, |_, [u, v]| [u * 10., v]);
    author::set_location(&mut h.engine, "Banner", [0., 0., 5.]).unwrap();
    let path = h.path("lint/baseline.json");
    let saved = lint(
        &mut h,
        json!({"save_baseline": path, "include_static": true}),
    );
    assert_eq!(kinds(&saved), ["clipping", "uv_anisotropy"], "{saved:#}");
    let file: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    assert_eq!(file["version"], 2);
    let entries = file["entries"].as_array().unwrap();
    assert_eq!(
        entries[0],
        json!([{"frame":1,"objects":["Banner"],"kind":"uv_anisotropy","triangle":[0,1,2]},
            entries[0][1], true])
    );
    assert_eq!(entries.len(), 3);
    assert_eq!(
        entries[2],
        json!([{"frame":1,"objects":["A","B"],"kind":"clipping","triangle":null}, 500.0, true])
    );

    let unchanged = lint(&mut h, json!({"baseline": path}));
    assert!(kinds(&unchanged).is_empty(), "{unchanged:#}");
    assert_eq!(
        (unchanged["errors"].clone(), unchanged["ok"].clone()),
        (json!(0), json!(true))
    );

    cube(&mut h, "C", 1., [0., 1.5, 0.]);
    let grown = lint(&mut h, json!({"baseline": path}));
    assert_eq!(grown["findings"].as_array().unwrap().len(), 2, "{grown:#}");
    for (objects, change) in [(["A", "C"], "new"), (["B", "C"], "new")] {
        let row = grown["findings"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["objects"] == json!(objects))
            .unwrap();
        assert_eq!(
            (row["kind"].clone(), row["change"].clone()),
            (json!("clipping"), json!(change))
        );
    }
    let allowed = lint(
        &mut h,
        json!({"baseline": path, "allowlist": [
            {"a": "C", "b": "B", "reason": "bolted"}
        ]}),
    );
    assert_eq!(allowed["findings"].as_array().unwrap().len(), 1);
    assert_eq!(allowed["findings"][0]["objects"], json!(["A", "C"]));

    // A deeper crossing of a known pair names what it was.
    author::set_location(&mut h.engine, "B", [1.25, 0., 0.]).unwrap();
    let worse = lint(&mut h, json!({"baseline": path, "objects": ["A", "B"]}));
    let row = only(&worse, "clipping");
    assert_eq!(
        (row["change"].clone(), row["previous_value"].clone()),
        (json!("increased"), json!(500.))
    );
    assert_eq!(row["depth_mm"]["max"], 750.);

    let err = h.err("scene.lint", json!({"baseline": h.path("missing.json")}));
    assert_eq!(err.code, ErrorCode::ValidationError);
    std::fs::write(h.path("old.json"), r#"{"version":9,"entries":[]}"#).unwrap();
    let err = h.err("scene.lint", json!({"baseline": h.path("old.json")}));
    assert_eq!(err.message, "Unsupported lint baseline version");
}

#[test]
fn a_sweep_samples_each_frame_and_puts_the_playhead_back() {
    let mut h = Harness::empty();
    cube(&mut h, "A", 1., [0., 0., 0.]);
    cube(&mut h, "B", 1., [1.5, 0., 0.]);
    let result = lint(
        &mut h,
        json!({"frames": "2:6", "step": 2, "include_static": true}),
    );
    assert_eq!(result["frames"], json!([2, 4, 6]));
    let row = only(&result, "clipping");
    assert_eq!(row["motion"], "static");
    assert_eq!(
        (
            row["first_frame"].clone(),
            row["last_frame"].clone(),
            row["frames_affected"].clone()
        ),
        (json!(2), json!(6), json!(3))
    );
    assert_eq!(
        lint(&mut h, json!({"frames": [7, 3, 3]}))["frames"],
        json!([3, 7])
    );
    assert_eq!(lint(&mut h, json!({"frames": 5}))["frames"], json!([5]));
    for bad in [
        json!({"frames": "6:2"}),
        json!({"frames": "a:b"}),
        json!({"frames": 3, "step": 2}),
    ] {
        let err = h.err("scene.lint", bad);
        assert_eq!(err.code, ErrorCode::ValidationError);
        assert!(
            err.message.starts_with("Use --frames START:END"),
            "{}",
            err.message
        );
    }
}

#[test]
fn a_moving_part_is_searched_and_dated() {
    let mut h = Harness::empty();
    cube(&mut h, "A", 1., [0., 0., 0.]);
    cube(&mut h, "B", 1., [5., 0.25, 0.25]);
    // B slides into A between frames 1 and 5.
    let b = h.engine.find(Kind::Object, "B").unwrap();
    h.engine
        .keyframe_insert(b, "location", 0, Some(1.))
        .unwrap();
    h.engine.frame_set(5).unwrap();
    author::set_location(&mut h.engine, "B", [1.5, 0.25, 0.25]).unwrap();
    h.engine
        .keyframe_insert(b, "location", 0, Some(5.))
        .unwrap();
    h.engine.frame_set(1).unwrap();

    // Apart at the first frame, though animated objects are always compared.
    assert!(kinds(&lint(&mut h, json!({}))).is_empty());
    let result = lint(&mut h, json!({"frames": "1:5"}));
    assert_eq!(result["frames"], json!([1, 2, 3, 4, 5]));
    let row = only(&result, "clipping");
    assert_eq!(row["objects"], json!(["A", "B"]));
    assert_eq!(
        (row["motion"].clone(), row["last_frame"].clone()),
        (json!("appeared"), json!(5))
    );
    assert_eq!(
        (row["frame"].clone(), row["depth_mm"]["max"].clone()),
        (json!(5), json!(500.))
    );
    let first = row["first_frame"].as_i64().unwrap();
    assert!((2..=5).contains(&first), "{row:#}");
    assert_eq!(row["frames_affected"], 5 - first + 1);
    // At the last frame alone the pair is found without asking for static ones.
    assert_eq!(kinds(&lint(&mut h, json!({"frames": 5}))), ["clipping"]);
}
/// An armature `Rig` at the origin with one upright unit bone per name, and `object`
/// bound to it by vertex groups.
fn bind(h: &mut Harness, object: &str, bones: &[&str]) -> ba_core::dom::Handle {
    let e = &mut h.engine;
    let armature = e.create(Kind::Armature, "Rig").unwrap();
    let rig = e.create_object("Rig", Some(armature)).unwrap();
    for (i, bone) in bones.iter().enumerate() {
        let x = i as f32;
        e.create_bone(armature, bone, [x, 0., 0.], [x, 0., 1.], None)
            .unwrap();
    }
    let object = e.find(Kind::Object, object).unwrap();
    let modifier = e.create_modifier(object, "ARMATURE", "Armature").unwrap();
    e.set_ptr(modifier, "object", Some(rig)).unwrap();
    object
}

#[test]
fn rig_weights_are_audited_per_vertex() {
    let mut h = Harness::empty();
    cube(&mut h, "Skin", 1., [0., 0., 0.]);
    let bones = ["Hip", "Spine", "Chest", "Neck", "Head"];
    let skin = bind(&mut h, "Skin", &bones);
    let e = &mut h.engine;
    // Vertex 0 hangs on all five bones, vertex 1 sums to 1.8, the rest are bound once.
    for bone in bones {
        e.vertex_group_assign(skin, bone, &[0], &[0.2], 0).unwrap();
    }
    e.vertex_group_assign(skin, "Hip", &[1], &[0.9], 0).unwrap();
    e.vertex_group_assign(skin, "Spine", &[1], &[0.9], 0)
        .unwrap();
    e.vertex_group_assign(skin, "Hip", &[2, 3, 4, 5], &[1.; 4], 0)
        .unwrap();
    e.vertex_group_assign(skin, "Pin", &[2], &[1.], 0).unwrap();

    assert!(kinds(&lint(&mut h, json!({}))).is_empty());
    let result = lint(&mut h, json!({"rig": true}));
    assert_eq!(
        kinds(&result),
        [
            "rig_unweighted",
            "rig_influences",
            "rig_unused_groups",
            "rig_unnormalized"
        ],
        "{result:#}"
    );
    assert_eq!(
        (result["errors"].clone(), result["warnings"].clone()),
        (json!(1), json!(3))
    );
    for row in result["findings"].as_array().unwrap() {
        assert_eq!(row["objects"], json!(["Skin"]));
        assert!(!row["fix_hint"].as_str().unwrap().is_empty());
    }
    let many = only(&result, "rig_influences");
    assert_eq!(
        (
            many["count"].clone(),
            many["influences"].clone(),
            many["limit"].clone(),
            many["worst_vertex"].clone()
        ),
        (json!(1), json!(5), json!(4), json!(0))
    );
    assert_eq!(
        (many["modifier"].clone(), many["armature"].clone()),
        (json!("Armature"), json!("Rig"))
    );
    assert_eq!(many["top_groups"].as_array().unwrap().len(), 5);
    assert_eq!(many["severity"], "warning");
    let drift = only(&result, "rig_unnormalized");
    assert_eq!(
        (drift["count"].clone(), drift["worst_vertex"].clone()),
        (json!(1), json!(1))
    );
    assert!((drift["weight_sum"].as_f64().unwrap() - 1.8).abs() < 1e-6);
    assert_eq!(drift["tolerance"], 0.02);
    let loose = only(&result, "rig_unweighted");
    assert_eq!(
        (loose["count"].clone(), loose["vertices"].clone()),
        (json!(2), json!([6, 7]))
    );
    assert_eq!(loose["severity"], "error");
    let spare = only(&result, "rig_unused_groups");
    assert_eq!(
        (spare["count"].clone(), spare["non_deform"].clone()),
        (json!(1), json!(["Pin"]))
    );

    let relaxed = lint(&mut h, json!({"rig": true, "rig_max_influences": 5}));
    assert!(!kinds(&relaxed).contains(&"rig_influences"));
    let only_rig = lint(&mut h, json!({"rig": true, "objects": ["Rig"]}));
    assert!(kinds(&only_rig).is_empty(), "{only_rig:#}");
}

#[test]
fn rig_bindings_and_bones_are_checked() {
    let mut h = Harness::empty();
    cube(&mut h, "Skin", 1., [0., 0., 0.]);
    let skin = bind(&mut h, "Skin", &["Root"]);
    let e = &mut h.engine;
    e.vertex_group_assign(skin, "Root", &[0, 1, 2, 3, 4, 5, 6, 7], &[1.; 8], 0)
        .unwrap();
    let clean = lint(&mut h, json!({"rig": true}));
    assert!(kinds(&clean).is_empty(), "{clean:#}");

    // A stub of a bone, a mesh moved off its armature and a modifier with nothing to follow.
    let e = &mut h.engine;
    let armature = e.find(Kind::Armature, "Rig").unwrap();
    e.create_bone(armature, "Stub", [0., 0., 2.], [0., 0., 2.00005], None)
        .unwrap();
    e.create_modifier(skin, "ARMATURE", "Spare").unwrap();
    author::set_transform(
        &mut h.engine,
        "Skin",
        Some([0., 0., 0.5]),
        None,
        Some([1., 1., 2.]),
    )
    .unwrap();
    let result = lint(&mut h, json!({"rig": true}));
    let stub = only(&result, "rig_short_bone");
    assert_eq!(
        (stub["objects"].clone(), stub["bone"].clone()),
        (json!(["Rig"]), json!("Stub"))
    );
    assert!(
        (stub["length_m"].as_f64().unwrap() - 5e-5).abs() < 1e-6,
        "{stub:#}"
    );
    let spare = only(&result, "rig_missing_target");
    assert_eq!(
        (spare["modifier"].clone(), spare["severity"].clone()),
        (json!("Spare"), json!("error"))
    );
    let offset = only(&result, "rig_bind_offset");
    assert_eq!(
        (offset["modifier"].clone(), offset["armature"].clone()),
        (json!("Armature"), json!("Rig"))
    );
    assert_eq!(offset["mesh_to_armature"].as_array().unwrap().len(), 16);
    let scale = only(&result, "rig_scale");
    assert_eq!(scale["objects"], json!(["Skin"]));
    assert_eq!(scale["world_axis_lengths"], json!([1., 1., 2.]));
    assert_eq!(
        (result["errors"].clone(), result["warnings"].clone()),
        (json!(2), json!(2))
    );
}

#[test]
fn near_gap_limit_defaults_to_10_and_zero_disables() {
    assert_eq!(near_gap_limit(&json!({})), Some(10.));
    assert_eq!(near_gap_limit(&json!({"near_gap_mm":0})), None);
    assert_eq!(near_gap_limit(&json!({"near_gap_mm":0.1})), Some(0.1));
    assert_eq!(near_gap_limit(&json!({"near_gap_mm":5})), Some(5.));
    assert_eq!(near_gap_limit(&json!({"near_gap_mm":-1})), None);
}

/// Moves `object` out of the scene's own collection into a new one that renders skip.
fn hide_in_collection(h: &mut Harness, object: &str, collection: &str) {
    let e = &mut h.engine;
    let object = e.find(Kind::Object, object).unwrap();
    let scene = e.active_scene().unwrap();
    let hidden = e.create(Kind::Collection, collection).unwrap();
    e.link_child(scene, hidden).unwrap();
    e.link_object(hidden, object).unwrap();
    e.unlink_object(scene, object).unwrap();
    e.set_json(hidden, "hide_render", json!(true)).unwrap();
}

#[test]
fn a_collection_hidden_from_renders_is_left_out() {
    let mut h = Harness::factory();
    look_down_the_diagonal(&mut h);
    cube(&mut h, "B", 1., [1.5, 0.25, 0.25]);
    cube(&mut h, "Cutter", 1., [-1.5, 0.25, 0.25]);
    cube(&mut h, "Crate", 4., [0., 0., 0.]);
    hide_in_collection(&mut h, "Cutter", "Cutters");
    hide_in_collection(&mut h, "Crate", "Packaging");
    // Neither is scanned, and the crate around the scene hides nothing.
    let result = lint(&mut h, json!({"include_static": true}));
    let row = only(&result, "clipping");
    assert_eq!(kinds(&result).len(), 1, "{result:#}");
    assert_eq!(row["objects"], json!(["B", "Cube"]));
    assert_eq!(row["visible"], true);
    // B and the cube are the rendered objects without a material.
    let quiet = lint(&mut h, json!({"profile": "geometry_only"}));
    assert_eq!(
        (
            quiet["suppressed_count"].clone(),
            quiet["suppressed_codes"].clone()
        ),
        (json!(2), json!(["no_material"]))
    );
    // Naming an object scans it wherever it is.
    let named = lint(
        &mut h,
        json!({"include_static": true, "objects": ["Cube", "Cutter"]}),
    );
    assert_eq!(
        only(&named, "clipping")["objects"],
        json!(["Cube", "Cutter"])
    );
}

#[test]
fn a_relative_image_path_of_an_unsaved_document_names_no_file() {
    let mut h = Harness::empty();
    // Read from the filesystem root this would be a file that exists.
    let stored = "//etc/hosts";
    assert!(std::path::Path::new(&stored[1..]).is_file() || cfg!(windows));
    let image = h.engine.create(Kind::Image, "Label").unwrap();
    h.engine.set_image_filepath(image, stored).unwrap();
    let result = lint(&mut h, json!({"suppress": ["missing_texture"]}));
    assert_eq!(
        (
            result["suppressed_count"].clone(),
            result["suppressed_codes"].clone()
        ),
        (json!(1), json!(["missing_image"]))
    );
    // An absolute path is read where it says.
    let present = h.path("label.png");
    std::fs::write(&present, b"png").unwrap();
    h.engine.set_image_filepath(image, &present).unwrap();
    assert_eq!(
        lint(&mut h, json!({"suppress": ["missing_image"]}))["suppressed_count"],
        0
    );
    std::fs::remove_file(&present).unwrap();
    assert_eq!(
        lint(&mut h, json!({"suppress": ["missing_image"]}))["suppressed_count"],
        1
    );
}

#[test]
fn an_animated_pose_is_checked_at_each_frame() {
    let mut h = Harness::empty();
    cube(&mut h, "Skin", 1., [0., 0., 0.]);
    let skin = bind(&mut h, "Skin", &["Root"]);
    let e = &mut h.engine;
    e.vertex_group_assign(skin, "Root", &[0, 1, 2, 3, 4, 5, 6, 7], &[1.; 8], 0)
        .unwrap();
    assert!(kinds(&lint(&mut h, json!({"rig": true}))).is_empty());
    // An action turns the bone 143 degrees about its length at frame 1 and back by
    // frame 4. The channel the document stores is at rest: only the frames tell.
    let key = |h: &mut Harness, turn: f32, frame: f64| {
        let turned = Stored {
            euler: [0., turn, 0.],
            ..Stored::at_rest("Root")
        };
        h.engine = with_pose(&h.engine, "Rig", &[turned]);
        let rig = h.engine.find(Kind::Object, "Rig").unwrap();
        h.engine
            .keyframe_insert(rig, "pose.bones[\"Root\"].rotation_euler", 1, Some(frame))
            .unwrap();
    };
    key(&mut h, 2.5, 1.);
    key(&mut h, 0., 4.);
    let result = lint(&mut h, json!({"rig": true, "frames": "1:4"}));
    assert_eq!(kinds(&result), ["rig_twist"], "{result:#}");
    let row = only(&result, "rig_twist");
    assert_eq!(
        (row["objects"].clone(), row["bone"].clone()),
        (json!(["Rig"]), json!("Root"))
    );
    assert_eq!(row["first_frame"], 1);
    assert!(row["frames_affected"].as_u64().unwrap() < 4, "{row:#}");
    let worst = row["twist_deg"].as_f64().unwrap();
    assert!((worst - 2.5f64.to_degrees()).abs() < 1e-3, "{row:#}");
    // At the frame the action has brought the bone back, nothing is wrong.
    let result = lint(&mut h, json!({"rig": true, "frames": [4]}));
    assert!(kinds(&result).is_empty(), "{result:#}");
    // An object's own animation leaves its bones where the channels put them.
    let mut h = Harness::empty();
    cube(&mut h, "Skin", 1., [0., 0., 0.]);
    bind(&mut h, "Skin", &["Root"]);
    let rig = h.engine.find(Kind::Object, "Rig").unwrap();
    h.engine
        .keyframe_insert(rig, "location", 0, Some(1.))
        .unwrap();
    assert!(!kinds(&lint(&mut h, json!({"rig": true}))).contains(&"rig_pose_unsolved"));
}
/// A head with a slab of hair sunk `depth` into its crown, parented to it.
fn head_with_hair(h: &mut Harness, depth: f32) {
    cube(h, "Head", 1., [0., 0., 0.]);
    let (low, high) = (1. - depth, 1.25);
    let positions: Vec<_> = author::cube(0.5)
        .positions
        .iter()
        .map(|p| [p[0], p[1], if p[2] < 0. { low } else { high }])
        .collect();
    let slab = author::from_polygons(&positions, &author::polygons(&author::cube(0.5)));
    author::create_mesh_object(&mut h.engine, "Hair", &slab, None).unwrap();
    let head = h.engine.find(Kind::Object, "Head").unwrap();
    let hair = h.engine.find(Kind::Object, "Hair").unwrap();
    h.engine.set_ptr(hair, "parent", Some(head)).unwrap();
}

#[test]
fn a_detail_seated_on_its_head_is_a_fitted_attachment() {
    let mut h = Harness::empty();
    head_with_hair(&mut h, 0.02);
    let result = lint(&mut h, json!({"include_static": true}));
    assert_eq!(
        (result["errors"].clone(), result["warnings"].clone()),
        (json!(0), json!(0))
    );
    assert!(kinds(&result).is_empty(), "{result:#}");
    assert_eq!(result["fitted_attachment_count"], 1);
    let row = &result["fitted_attachments"][0];
    assert_eq!(row["objects"], json!(["Hair", "Head"]));
    assert_eq!(
        (
            row["kind"].clone(),
            row["contact_kind"].clone(),
            row["severity"].clone()
        ),
        (json!("fitted_attachment"), json!("clipping"), json!("info"))
    );
    assert!(
        (row["depth_mm"]["max"].as_f64().unwrap() - 20.).abs() < 1e-3,
        "{row:#}"
    );
    // The original contact kind can be suppressed, and that drops the row.
    let quiet = lint(
        &mut h,
        json!({"include_static": true, "suppress": ["clipping"]}),
    );
    assert!(quiet.get("fitted_attachments").is_none());
    assert_eq!(quiet["suppressed_count"], 1);

    // Sunk a tenth of the head deep it is a crossing like any other.
    let mut h = Harness::empty();
    head_with_hair(&mut h, 0.2);
    let result = lint(&mut h, json!({"include_static": true}));
    assert_eq!(only(&result, "clipping")["severity"], "error");
    assert!(result.get("fitted_attachments").is_none());
    // A seated part that is no anatomy is a crossing too.
    let mut h = Harness::empty();
    head_with_hair(&mut h, 0.02);
    let hair = h.engine.find(Kind::Object, "Hair").unwrap();
    h.engine.set_json(hair, "name", json!("Crest")).unwrap();
    let result = lint(&mut h, json!({"include_static": true}));
    assert_eq!(
        only(&result, "clipping")["objects"],
        json!(["Crest", "Head"])
    );
    assert!(result.get("fitted_attachments").is_none());
}
/// Replaces the image `texture` gave `object`'s material by `pixels`.
fn repaint(h: &mut Harness, pixels: &image::RgbaImage) {
    let mut png = std::io::Cursor::new(vec![]);
    pixels.write_to(&mut png, image::ImageFormat::Png).unwrap();
    let image = h.engine.find(Kind::Image, "Label").unwrap();
    h.engine
        .set_image_packed_bytes(image, png.get_ref())
        .unwrap();
}

#[test]
fn a_flat_swatch_of_an_atlas_excuses_the_stretch_across_it() {
    let mut h = Harness::empty();
    // Stretched tenfold, inside the lower left quarter of the image.
    quads(&mut h, "Banner", 1, |_, [u, v]| {
        [0.05 + u * 0.4, 0.05 + v * 0.04]
    });
    texture(&mut h, "Banner");
    let mut pixels = image::RgbaImage::from_pixel(64, 64, image::Rgba([40, 90, 200, 255]));
    repaint(&mut h, &pixels);
    assert!(kinds(&lint(&mut h, json!({}))).is_empty());
    // A texel of another colour under the face, and the stretch shows.
    pixels.put_pixel(10, 60, image::Rgba([255, 255, 255, 255]));
    repaint(&mut h, &pixels);
    let result = lint(&mut h, json!({}));
    assert_eq!(kinds(&result), ["uv_anisotropy"], "{result:#}");
    assert!((result["findings"][0]["ratio"].as_f64().unwrap() - 10.).abs() < 1e-6);
}

#[test]
fn a_listed_object_disabled_everywhere_is_still_checked() {
    let mut h = Harness::empty();
    cube(&mut h, "Skin", 1., [0., 0., 0.]);
    let skin = bind(&mut h, "Skin", &["Root"]);
    let e = &mut h.engine;
    e.vertex_group_assign(skin, "Root", &[0, 1, 2, 3], &[1.; 4], 0)
        .unwrap();
    for flag in ["hide_viewport", "hide_render"] {
        e.set_json(skin, flag, json!(true)).unwrap();
    }
    // Left out of the default scan, and audited when named.
    assert!(kinds(&lint(&mut h, json!({"rig": true}))).is_empty());
    let result = lint(
        &mut h,
        json!({"rig": true, "objects": ["Skin"], "frames": [1, 2]}),
    );
    let row = only(&result, "rig_unweighted");
    assert_eq!(
        (row["count"].clone(), row["frames_affected"].clone()),
        (json!(4), json!(2))
    );
}

/// The document with the bytes of field `path` of the `ty` record at `old` replaced.
fn patched(
    engine: &ba_core::dom::NativeEngine,
    old: u64,
    ty: &str,
    path: &str,
    value: &[u8],
) -> ba_core::dom::NativeEngine {
    let mut raw = engine.document().as_bytes().to_vec();
    let base = ba_data_abi::blend::Blend::parse(&raw).unwrap();
    let (offset, size) = field(base.dna(), ty, path);
    let start = base.block(old).unwrap().start + offset;
    raw[start..start + size].fill(0);
    raw[start..start + value.len().min(size)].copy_from_slice(&value[..value.len().min(size)]);
    ba_core::dom::NativeEngine::from_bytes(&raw).unwrap()
}

#[test]
fn a_binding_mask_is_inverted_by_its_own_bit_only() {
    let mut h = Harness::empty();
    cube(&mut h, "Skin", 1., [0., 0., 0.]);
    let skin = bind(&mut h, "Skin", &["Root"]);
    let e = &mut h.engine;
    e.vertex_group_assign(skin, "Mask", &[0, 1, 2, 3], &[1.; 4], 0)
        .unwrap();
    e.vertex_group_assign(skin, "Root", &[4, 5, 6, 7], &[1.; 4], 0)
        .unwrap();
    let modifier = e.find_modifier(skin, "Armature").unwrap().old();
    let with_flags = |h: &mut Harness, flags: u8| {
        h.engine = patched(
            &h.engine,
            modifier,
            "ArmatureModifierData",
            "defgrp_name",
            b"Mask",
        );
        h.engine = patched(
            &h.engine,
            modifier,
            "ArmatureModifierData",
            "deformflag",
            &[flags],
        );
        lint(h, json!({"rig": true}))
    };
    // Vertex groups with the mask inverted: the bound half is the half outside it.
    let inverted = with_flags(&mut h, 1 | 16);
    assert!(kinds(&inverted).is_empty(), "{inverted:#}");
    // Preserve Volume inverts nothing: the masked half has no deform weight.
    for flags in [1, 1 | 4] {
        let result = with_flags(&mut h, flags);
        let row = only(&result, "rig_unweighted");
        assert_eq!(row["vertices"], json!([0, 1, 2, 3]), "flags {flags}");
        assert_eq!(kinds(&result).len(), 1, "{result:#}");
    }
    // Envelopes alone bind without groups; neither is no binding at all.
    assert!(kinds(&with_flags(&mut h, 2)).is_empty());
    assert_eq!(kinds(&with_flags(&mut h, 4 | 16)), ["rig_no_binding"]);
}

#[test]
fn a_skinned_card_on_a_skinned_head_is_a_fitted_attachment() {
    let mut h = Harness::empty();
    cube(&mut h, "Head", 1., [0., 0., 0.]);
    // A tilted brow card: 20 mm into the crown at one edge, 50 mm proud at the other.
    let card = author::from_polygons(
        &[
            [-0.3, -0.3, 0.98],
            [0.3, -0.3, 0.98],
            [0.3, 0.3, 1.05],
            [-0.3, 0.3, 1.05],
        ],
        &[vec![0, 1, 2, 3]],
    );
    author::create_mesh_object(&mut h.engine, "Brow", &card, None).unwrap();
    let e = &mut h.engine;
    let armature = e.create(Kind::Armature, "Rig").unwrap();
    let rig = e.create_object("Rig", Some(armature)).unwrap();
    e.create_bone(armature, "Head", [0., 0., 0.], [0., 0., 1.], None)
        .unwrap();
    for (name, vertices) in [("Head", 8), ("Brow", 4)] {
        let object = e.find(Kind::Object, name).unwrap();
        let modifier = e.create_modifier(object, "ARMATURE", "Armature").unwrap();
        e.set_ptr(modifier, "object", Some(rig)).unwrap();
        let all: Vec<i32> = (0..vertices).collect();
        e.vertex_group_assign(object, "Head", &all, &vec![1.; all.len()], 0)
            .unwrap();
    }
    let result = lint(&mut h, json!({"include_static": true}));
    assert_eq!(result["errors"], 0, "{result:#}");
    assert_eq!(result["fitted_attachment_count"], 1);
    let row = &result["fitted_attachments"][0];
    assert_eq!(row["objects"], json!(["Brow", "Head"]));
    assert_eq!(row["contact_kind"], "clipping");
}

#[test]
fn padding_for_a_missing_map_is_not_an_unwrap_under_any_modifier() {
    for modifier in ["SUBSURF", "TRIANGULATE", "MIRROR"] {
        let mut h = Harness::empty();
        cube(&mut h, "Bare", 1., [0., 0., 0.]);
        texture(&mut h, "Bare");
        let bare = h.engine.find(Kind::Object, "Bare").unwrap();
        h.engine.create_modifier(bare, modifier, "Stack").unwrap();
        let result = lint(&mut h, json!({}));
        assert_eq!(kinds(&result), ["uv_missing"], "{modifier}: {result:#}");
        assert_eq!(result["errors"], 1);
    }
}

#[test]
fn haze_around_the_scene_hides_nothing() {
    use crate::native_core_ops::camera::project::fixtures::volume_only_material;
    let mut h = Harness::factory();
    look_down_the_diagonal(&mut h);
    cube(&mut h, "B", 1., [1.5, 0.25, 0.25]);
    cube(&mut h, "Fog", 4., [0., 0., 0.]);
    let fog = h.engine.create(Kind::Material, "Mist").unwrap();
    h.engine.enable_nodes(fog).unwrap();
    let object = h.engine.find(Kind::Object, "Fog").unwrap();
    h.engine.append_material(object, fog).unwrap();
    let params = json!({"include_static": true, "allowlist": [
        {"a": "Fog", "b": "*", "reason": "atmosphere"}
    ]});
    // A box that renders a surface is in the way of everything inside it.
    let boxed = lint(&mut h, params.clone());
    assert!(kinds(&boxed).is_empty(), "{boxed:#}");
    // The same box as a volume is seen through, by rays and by the depth buffer.
    volume_only_material(&mut h.engine, fog);
    let result = lint(&mut h, params);
    let row = only(&result, "clipping");
    assert_eq!(row["objects"], json!(["B", "Cube"]));
    assert_eq!(row["visible"], true);
    assert_eq!(result["errors"], 1);
}
#[test]
fn a_bone_that_takes_scale_its_own_way_is_posed_by_the_scene() {
    let mut h = Harness::empty();
    cube(&mut h, "Skin", 1., [0., 0., 0.]);
    let skin = bind(&mut h, "Skin", &["Root"]);
    let e = &mut h.engine;
    let armature = e.find(Kind::Armature, "Rig").unwrap();
    let root = e.find_bone(armature, "Root").unwrap();
    let child = e
        .create_bone(armature, "Child", [0., 0., 1.], [0., 0., 2.], Some(root))
        .unwrap()
        .old();
    e.vertex_group_assign(skin, "Root", &[0, 1, 2, 3], &[1.; 4], 0)
        .unwrap();
    e.vertex_group_assign(skin, "Child", &[4, 5, 6, 7], &[1.; 4], 0)
        .unwrap();
    assert!(kinds(&lint(&mut h, json!({"rig": true}))).is_empty());
    // Not inheriting the parent's scale is a pose the stored channels are not composed
    // for: the scene's own evaluation of it is what gets checked.
    h.engine = patched(&h.engine, child, "Bone", "inherit_scale_mode", &[3]);
    let result = lint(&mut h, json!({"rig": true}));
    assert!(kinds(&result).is_empty(), "{result:#}");
    let twisted = Stored {
        euler: [0., 2.5, 0.],
        ..Stored::at_rest("Child")
    };
    h.engine = with_pose(&h.engine, "Rig", &[twisted]);
    let result = lint(&mut h, json!({"rig": true}));
    assert_eq!(bones_of(&result, "rig_twist"), ["Child"], "{result:#}");
    assert!(!kinds(&result).contains(&"rig_pose_unsolved"));
    // A hinge is composed from the stored channels.
    h.engine = patched(&h.engine, child, "Bone", "inherit_scale_mode", &[0]);
    h.engine = patched(&h.engine, child, "Bone", "flag", &(1i32 << 9).to_le_bytes());
    let result = lint(&mut h, json!({"rig": true}));
    assert_eq!(bones_of(&result, "rig_twist"), ["Child"], "{result:#}");
}
/// Where field `path` of struct `ty` lies in a record, and how wide it is.
fn field(dna: &ba_data_abi::blend::Dna, ty: &str, path: &str) -> (usize, usize) {
    let mut index = dna.find(ty).unwrap();
    let (mut offset, mut size) = (0, 0);
    for part in path.split('.') {
        let field = dna.field(index, part).unwrap();
        offset += field.offset;
        size = field.size;
        index = dna.find(dna.type_name(field.ty)).unwrap_or(index);
    }
    (offset, size)
}

/// Writes a value into the named field of a record being built.
type Put<'a> = &'a mut dyn FnMut(&str, &[u8]);

/// A pose channel to store for a bone: its location, its rotation (XYZ Euler angles, or a
/// quaternion when given) and, when constrained, the owner space of a constraint without
/// settings or the bone of the same rig whose rotation it copies.
struct Stored<'a> {
    bone: &'a str,
    location: [f32; 3],
    euler: [f32; 3],
    quaternion: Option<[f32; 4]>,
    space: Option<u8>,
    copies: Option<&'a str>,
}

impl<'a> Stored<'a> {
    fn at_rest(bone: &'a str) -> Self {
        Self {
            bone,
            location: [0.; 3],
            euler: [0.; 3],
            quaternion: None,
            space: None,
            copies: None,
        }
    }
}

/// The document with `channels` as the pose of the armature object `rig`: what the engine
/// cannot author.
fn with_pose(
    engine: &ba_core::dom::NativeEngine,
    rig: &str,
    channels: &[Stored<'_>],
) -> ba_core::dom::NativeEngine {
    let mut raw = engine.document().as_bytes().to_vec();
    let base = ba_data_abi::blend::Blend::parse(&raw).unwrap();
    let (dna, header) = (base.dna(), base.header());
    let pointer = header.pointer_size;
    let object = base.objects().find(|o| o.name == rig).unwrap();
    let owner = *base.block(object.old).unwrap();
    // Addresses past every block's.
    let free = base.blocks().iter().map(|b| b.old).max().unwrap_or(0) + 0x1000;
    let (pose, channel, constraint, settings) = (
        free,
        |i: usize| free + 0x100 * (i as u64 + 1),
        |i: usize| free + 0x100 * (channels.len() + i + 1) as u64,
        |i: usize| free + 0x100 * (2 * channels.len() + i + 1) as u64,
    );
    let mut appended = Vec::new();
    let mut record = |ty: &str, old: u64, fill: &dyn Fn(Put<'_>)| {
        let sdna = dna.find(ty).unwrap();
        let size = dna.structure(sdna).unwrap().size;
        let mut payload = vec![0u8; size];
        fill(&mut |path: &str, value: &[u8]| {
            let (at, width) = field(dna, ty, path);
            let n = value.len().min(width);
            payload[at..at + n].copy_from_slice(&value[..n]);
        });
        let block = ba_data_abi::blend::Block {
            code: *b"DATA",
            old,
            sdna,
            count: 1,
            len: size,
            start: 0,
        };
        appended.extend(block.encode(header).unwrap());
        appended.extend(payload);
    };
    let address = |old: u64| old.to_le_bytes()[..pointer].to_vec();
    let floats = |values: &[f32]| {
        values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>()
    };
    let last = channels.len().saturating_sub(1);
    record("bPose", pose, &|put| {
        if !channels.is_empty() {
            put("chanbase.first", &address(channel(0)));
            put("chanbase.last", &address(channel(last)));
        }
    });
    let scale = if dna
        .field(dna.find("bPoseChannel").unwrap(), "scale")
        .is_some()
    {
        "scale"
    } else {
        "size"
    };
    for (i, stored) in channels.iter().enumerate() {
        record("bPoseChannel", channel(i), &|put| {
            if i < last {
                put("next", &address(channel(i + 1)));
            }
            if i > 0 {
                put("prev", &address(channel(i - 1)));
            }
            put("name", stored.bone.as_bytes());
            put("loc", &floats(&stored.location));
            put("eul", &floats(&stored.euler));
            put(
                "quat",
                &floats(&stored.quaternion.unwrap_or([1., 0., 0., 0.])),
            );
            put("rotmode", &[u8::from(stored.quaternion.is_none())]);
            put(scale, &floats(&[1.; 3]));
            if stored.space.is_some() || stored.copies.is_some() {
                put("constraints.first", &address(constraint(i)));
                put("constraints.last", &address(constraint(i)));
            }
        });
        if let Some(space) = stored.space {
            record("bConstraint", constraint(i), &|put| {
                put("name", b"Follow");
                // A kind with no settings of its own to read.
                put("type", &[15]);
                put("ownspace", &[space]);
                put("enforce", &floats(&[1.]));
            });
        } else if let Some(copied) = stored.copies {
            record("bConstraint", constraint(i), &|put| {
                put("name", b"Copy");
                // Copy Rotation, in world space.
                put("type", &[8]);
                put("data", &address(settings(i)));
                put("enforce", &floats(&[1.]));
            });
            record("bRotateLikeConstraint", settings(i), &|put| {
                put("tar", &address(object.old));
                put("subtarget", copied.as_bytes());
                // All three axes.
                put("flag", &[7]);
            });
        }
    }
    let (at, width) = field(dna, "Object", "pose");
    raw[owner.start + at..][..width].copy_from_slice(&address(pose)[..width]);
    let end = owner.start + owner.len;
    raw.splice(end..end, appended);
    ba_core::dom::NativeEngine::from_bytes(&raw).unwrap()
}

/// An armature object `Rig` with one upright unit bone per name and nothing bound to it.
fn rig_of(h: &mut Harness, bones: &[&str]) {
    let e = &mut h.engine;
    let armature = e.create(Kind::Armature, "Rig").unwrap();
    e.create_object("Rig", Some(armature)).unwrap();
    for (i, bone) in bones.iter().enumerate() {
        let x = i as f32;
        e.create_bone(armature, bone, [x, 0., 0.], [x, 0., 1.], None)
            .unwrap();
    }
}

fn bones_of<'a>(result: &'a Value, kind: &str) -> Vec<&'a str> {
    result["findings"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|row| row["kind"] == kind)
        .filter_map(|row| row["bone"].as_str())
        .collect()
}

#[test]
fn one_bad_channel_does_not_hide_the_pose_of_the_rig() {
    let mut h = Harness::empty();
    rig_of(&mut h, &["Bad", "Twisted", "Still"]);
    let twisted = Stored {
        euler: [0., 2.5, 0.],
        ..Stored::at_rest("Twisted")
    };
    // The stored pose is read: a bone turned 143 degrees about its length.
    h.engine = with_pose(
        &h.engine,
        "Rig",
        &[Stored::at_rest("Bad"), Stored { ..twisted }],
    );
    let result = lint(&mut h, json!({"rig": true}));
    assert_eq!(kinds(&result), ["rig_twist"], "{result:#}");
    assert_eq!(bones_of(&result, "rig_twist"), ["Twisted"]);
    // A location or a rotation that is no number is that bone's defect, and the others
    // keep their pose.
    for bad in [
        Stored {
            location: [f32::NAN, 0., 0.],
            ..Stored::at_rest("Bad")
        },
        Stored {
            euler: [0., f32::INFINITY, 0.],
            ..Stored::at_rest("Bad")
        },
        Stored {
            quaternion: Some([f32::NAN, 0., 0., 0.]),
            ..Stored::at_rest("Bad")
        },
    ] {
        h.engine = with_pose(&h.engine, "Rig", &[bad, Stored { ..twisted }]);
        let result = lint(&mut h, json!({"rig": true}));
        assert_eq!(
            bones_of(&result, "rig_nonfinite_bone"),
            ["Bad"],
            "{result:#}"
        );
        assert_eq!(bones_of(&result, "rig_twist"), ["Twisted"], "{result:#}");
        assert_eq!(
            (result["errors"].clone(), result["warnings"].clone()),
            (json!(1), json!(1))
        );
    }
}

#[test]
fn a_constraint_the_scene_cannot_solve_leaves_the_pose_unchecked() {
    for space in [0, 4] {
        let mut h = Harness::empty();
        rig_of(&mut h, &["Hand", "Twisted"]);
        let channels = [
            Stored {
                space: Some(space),
                ..Stored::at_rest("Hand")
            },
            Stored {
                euler: [0., 2.5, 0.],
                ..Stored::at_rest("Twisted")
            },
        ];
        h.engine = with_pose(&h.engine, "Rig", &channels);
        let result = lint(&mut h, json!({"rig": true}));
        let row = only(&result, "rig_pose_unsolved");
        assert_eq!(kinds(&result).len(), 1, "space {space}: {result:#}");
        assert_eq!(
            (row["objects"].clone(), row["severity"].clone()),
            (json!(["Rig"]), json!("warning"))
        );
        assert_eq!(
            (row["animated"].clone(), row["constrained_bones"].clone()),
            (json!(false), json!(["Hand"]))
        );
        assert_eq!(row["skipped"], json!(["rig_twist"]));
        // Why the scene's evaluator gave up on the rig.
        let reason = row["reason"].as_str().unwrap();
        assert!(
            reason.starts_with("armature 'Rig' cannot be posed: "),
            "{reason}"
        );
        assert!(row["fix_hint"].as_str().unwrap().contains("twist"));
        assert_eq!(
            (result["errors"].clone(), result["warnings"].clone()),
            (json!(0), json!(1))
        );
    }
}

#[test]
fn a_constrained_bone_is_checked_where_its_constraint_puts_it() {
    let mut h = Harness::empty();
    rig_of(&mut h, &["Driver", "Follower", "Still"]);
    // The follower's own channel is at rest; it copies a bone turned about its length.
    let channels = [
        Stored {
            euler: [0., 2.5, 0.],
            ..Stored::at_rest("Driver")
        },
        Stored::at_rest("Follower"),
    ];
    h.engine = with_pose(&h.engine, "Rig", &channels);
    let result = lint(&mut h, json!({"rig": true}));
    assert_eq!(bones_of(&result, "rig_twist"), ["Driver"], "{result:#}");
    let channels = [
        Stored { ..channels[0] },
        Stored {
            copies: Some("Driver"),
            ..Stored::at_rest("Follower")
        },
    ];
    h.engine = with_pose(&h.engine, "Rig", &channels);
    let result = lint(&mut h, json!({"rig": true}));
    assert_eq!(kinds(&result), ["rig_twist", "rig_twist"], "{result:#}");
    assert_eq!(
        bones_of(&result, "rig_twist"),
        ["Driver", "Follower"],
        "{result:#}"
    );
    for row in result["findings"].as_array().unwrap() {
        let twist = row["twist_deg"].as_f64().unwrap();
        assert!((twist - 2.5f64.to_degrees()).abs() < 1e-3, "{row:#}");
    }
}
/// Saves a scene holding one cube `Prop` and loads it into `h` as a library override: the
/// document then has the override and the linked object it stands for, both named `Prop`.
fn override_prop(h: &mut Harness) {
    let mut library = Harness::empty();
    cube(&mut library, "Prop", 1., [0., 0., 0.]);
    let path = h.path("props.blend");
    library.engine.save(&path).unwrap();
    let request = json!({
        "path": path, "link": true, "override": true,
        "datablocks": {"objects": ["Prop"]},
    });
    h.engine.library_json("load", &request.to_string()).unwrap();
    let named: Vec<_> = h
        .engine
        .document()
        .objects()
        .filter(|o| o.name == "Prop")
        .collect();
    assert_eq!(named.len(), 2, "an override and what it overrides");
}

#[test]
fn an_overridden_object_is_linted_as_the_one_in_the_scene() {
    let mut h = Harness::empty();
    cube(&mut h, "A", 1., [1.5, 0.25, 0.25]);
    override_prop(&mut h);
    let entries = selection::canonical(&h.engine).unwrap();
    let prop: Vec<_> = entries.iter().filter(|e| e.info.name == "Prop").collect();
    assert_eq!(prop.len(), 1);
    assert!(prop[0].info.in_scene && prop[0].info.renders);
    let record = h.engine.document().get(prop[0].old).unwrap();
    assert_eq!(
        record.ptr("id.lib"),
        0,
        "the override, not the linked object"
    );

    let result = lint(&mut h, json!({"include_static": true}));
    assert_eq!(only(&result, "clipping")["objects"], json!(["A", "Prop"]));
    let named = lint(
        &mut h,
        json!({"include_static": true, "objects": ["Prop", "A"]}),
    );
    assert_eq!(only(&named, "clipping")["objects"], json!(["A", "Prop"]));
    // Both render without a material; each name counts once.
    let quiet = lint(&mut h, json!({"profile": "geometry_only"}));
    assert_eq!(quiet["suppressed_count"], 2, "{quiet:#}");
}

#[test]
fn a_playhead_between_frames_is_linted_where_it_stands() {
    let mut h = Harness::empty();
    cube(&mut h, "A", 1., [0., 0., 0.]);
    cube(&mut h, "B", 1., [5., 0.25, 0.25]);
    let b = h.engine.find(Kind::Object, "B").unwrap();
    h.engine
        .keyframe_insert(b, "location", 0, Some(1.))
        .unwrap();
    h.engine.frame_set(2).unwrap();
    author::set_location(&mut h.engine, "B", [1.5, 0.25, 0.25]).unwrap();
    h.engine
        .keyframe_insert(b, "location", 0, Some(2.))
        .unwrap();
    // Nine tenths of the way, B is already in A.
    h.engine.frame_set_subframe(1, 0.9).unwrap();
    let before = h.engine.exact_save().to_vec();
    let result = h.ok("scene.lint", json!({}));
    assert!(h.engine.exact_save() == before);
    assert_eq!(result["frames"], json!([1]));
    assert_eq!(only(&result, "clipping")["objects"], json!(["A", "B"]));
    // Asked for the frame itself, the scene is read there.
    assert!(kinds(&h.ok("scene.lint", json!({"frames": 1}))).is_empty());
    assert!(h.engine.exact_save() == before);
}

#[test]
fn a_crop_shows_the_frame_its_finding_was_measured_at() {
    let crop_at = |subframe: f32, name: &str| {
        let mut h = Harness::factory();
        look_down_the_diagonal(&mut h);
        cube(&mut h, "B", 1., [1.5, 0.25, 0.25]);
        // A slab that slides over the crossing during the frame.
        cube(&mut h, "Slab", 1.5, [40., 0., 3.]);
        let slab = h.engine.find(Kind::Object, "Slab").unwrap();
        h.engine
            .keyframe_insert(slab, "location", 0, Some(1.))
            .unwrap();
        h.engine.frame_set(2).unwrap();
        author::set_location(&mut h.engine, "Slab", [2., -1., 3.]).unwrap();
        h.engine
            .keyframe_insert(slab, "location", 0, Some(2.))
            .unwrap();
        h.engine.frame_set_subframe(1, subframe).unwrap();
        let dir = h.path(name);
        let result = h.ok(
            "scene.lint",
            json!({"frames": 1, "include_static": true, "crops": dir, "allowlist": [
                {"a": "Slab", "b": "*", "reason": "passing by"}
            ]}),
        );
        let path = only(&result, "clipping")["crop"]
            .as_str()
            .unwrap()
            .to_owned();
        (h, image::open(path).unwrap().into_rgba8())
    };
    let (_keep, whole) = crop_at(0., "whole");
    let (_kept, between) = crop_at(0.9, "between");
    assert!(whole == between, "the crop was rendered off the frame");
}

#[test]
fn rig_scale_is_the_scale_the_frame_evaluates() {
    let mut h = Harness::empty();
    cube(&mut h, "Skin", 1., [0., 0., 0.]);
    let skin = bind(&mut h, "Skin", &["Root"]);
    let e = &mut h.engine;
    e.vertex_group_assign(skin, "Root", &[0, 1, 2, 3, 4, 5, 6, 7], &[1.; 8], 0)
        .unwrap();
    // Even at frame 5, stretched where the document stands at frame 1.
    e.frame_set(5).unwrap();
    e.keyframe_insert(skin, "scale", 2, Some(5.)).unwrap();
    e.frame_set(1).unwrap();
    author::set_transform(e, "Skin", None, None, Some([1., 1., 2.])).unwrap();
    let e = &mut h.engine;
    e.keyframe_insert(skin, "scale", 2, Some(1.)).unwrap();
    let even = lint(&mut h, json!({"rig": true, "frames": 5}));
    assert!(kinds(&even).is_empty(), "{even:#}");
    let stretched = lint(&mut h, json!({"rig": true, "frames": 1}));
    let row = only(&stretched, "rig_scale");
    assert_eq!(row["scale"], json!([1., 1., 2.]));
    assert_eq!(row["world_axis_lengths"], json!([1., 1., 2.]));
}
