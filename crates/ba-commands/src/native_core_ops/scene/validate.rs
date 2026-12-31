//! scene.validate: read-only scene health checks.
//!
//! Every rule is Rust over what the engine reports and the document holds: the active camera,
//! lights without energy, meshes without geometry, render settings, and the health facts
//! (drivers, dependency loops, images, materials, compositor trees, zero scale). `targets`
//! adds geometric support and light evidence from the evaluated meshes.

mod health;
mod targets;

use super::inspect::{inspect_op, scene_facts, scene_samples};
use crate::native_core_ops::{NativeCommandContext, NativeRegistry};
use ba_data_abi::blend::Value as Record;
use ba_core::dom::NativeEngine;
use ba_core::engine_abi::CommandError;
use serde_json::{Value, json};
use std::collections::{BTreeSet, HashMap, HashSet};

fn push_issue(
    issues: &mut Vec<Value>,
    severity: &str,
    code: &str,
    object: Option<&str>,
    message: String,
) {
    issues.push(json!({
        "severity": severity,
        "code": code,
        "object": object,
        "message": message,
    }));
}

/// Whether a node tree, or a group nested in it however deep, holds a node of one of these
/// types. Each tree is read once, however many nodes use it and whether or not groups lead
/// back into each other.
fn tree_holds(tree: Record<'_>, idnames: &[&str]) -> bool {
    let mut seen = HashSet::from([tree.old()]);
    let mut pending = vec![tree];
    while let Some(tree) = pending.pop() {
        for node in tree.list("nodes") {
            if idnames.contains(&node.string("idname")) {
                return true;
            }
            if let Some(group) = node.follow("id")
                && group.ty() == "bNodeTree"
                && seen.insert(group.old())
            {
                pending.push(group);
            }
        }
    }
    false
}

/// What the active view layer enables: the objects that take part in renders and the ones
/// the viewport evaluates. An object is in when one of the collections that link it is.
#[derive(Default)]
struct Enabled {
    render: HashSet<u64>,
    viewport: HashSet<u64>,
}

/// Walk the scene's collections with the view layer's settings for each. A collection hidden
/// for renders or for viewports hides what is under it; one the view layer excludes takes its
/// own objects out, and one the view layer does not list is in. A scene from before
/// collections has its objects in a list of its own, and all of them are in.
fn enabled(engine: &NativeEngine) -> Enabled {
    const HIDE_VIEWPORT: i64 = 1;
    const HIDE_RENDER: i64 = 1 << 3;
    const LAYER_EXCLUDE: i64 = 1 << 4;
    const LAYER_HIDE: i64 = 1 << 7;
    let mut out = Enabled::default();
    let Some(scene) = engine
        .active_scene()
        .ok()
        .and_then(|scene| engine.value(scene).ok())
    else {
        return out;
    };
    if scene.field("master_collection").is_none() {
        for object in scene
            .list("base")
            .map(|base| base.ptr("object"))
            .filter(|object| *object != 0)
        {
            out.render.insert(object);
            out.viewport.insert(object);
        }
        return out;
    }
    let Some(master) = scene
        .follow("master_collection")
        .filter(|master| master.ty() == "Collection")
    else {
        return out;
    };
    // The settings a layer holds for the collections under it, by collection.
    fn under<'a>(layer: Option<Record<'a>>) -> HashMap<u64, Record<'a>> {
        let mut settings = HashMap::new();
        for child in layer
            .into_iter()
            .flat_map(|layer| layer.list("layer_collections"))
        {
            settings.entry(child.ptr("collection")).or_insert(child);
        }
        settings
    }
    let view_layer = engine
        .view_layer()
        .ok()
        .and_then(|layer| engine.value(layer).ok());
    // A collection, its layer settings, and whether renders and viewports reach it. A
    // collection linked under several parents is walked once per distinct answer.
    let key = |collection: Record<'_>, layer: Option<Record<'_>>, render: bool, viewport: bool| {
        (
            collection.old(),
            layer.map(|layer| layer.old()),
            render,
            viewport,
        )
    };
    let top = under(view_layer).get(&master.old()).copied();
    let mut seen = HashSet::from([key(master, top, true, true)]);
    let mut pending = vec![(master, top, true, true)];
    while let Some((collection, layer, render, viewport)) = pending.pop() {
        let flag = collection.int("flag");
        let layer_flag = layer.map_or(0, |layer| layer.int("flag"));
        let render = render && flag & HIDE_RENDER == 0;
        let viewport = viewport && flag & HIDE_VIEWPORT == 0 && layer_flag & LAYER_HIDE == 0;
        if layer_flag & LAYER_EXCLUDE == 0 {
            for link in collection.list("gobject") {
                let object = link.ptr("ob");
                if render {
                    out.render.insert(object);
                }
                if viewport {
                    out.viewport.insert(object);
                }
            }
        }
        let settings = under(layer);
        for child in collection.list("children") {
            if let Some(child) = child
                .follow("collection")
                .filter(|child| child.ty() == "Collection")
            {
                let layer = settings.get(&child.old()).copied();
                if seen.insert(key(child, layer, render, viewport)) {
                    pending.push((child, layer, render, viewport));
                }
            }
        }
    }
    out
}

/// Which issue codes a call leaves out, and what it left out.
struct Suppression<'a> {
    codes: BTreeSet<&'a str>,
    count: usize,
    matched: BTreeSet<String>,
    report: bool,
}

impl<'a> Suppression<'a> {
    fn new(params: &'a Value) -> Self {
        let mut codes: BTreeSet<_> = params["suppress"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect();
        let geometry = params["profile"] == "geometry_only";
        if geometry {
            codes.extend(["no_material", "missing_image"]);
        }
        if codes.contains("missing_texture") {
            codes.insert("missing_image");
        }
        Self {
            codes,
            count: 0,
            matched: BTreeSet::new(),
            report: geometry || params.get("suppress").is_some(),
        }
    }

    fn keep(&mut self, code: &str) -> bool {
        if !self.codes.contains(code) {
            return true;
        }
        self.count += 1;
        self.matched.insert(code.to_owned());
        false
    }

    fn receipt(self, result: &mut Value) {
        if self.report {
            result["suppressed_count"] = json!(self.count);
            result["suppressed_codes"] = json!(self.matched);
        }
    }
}

fn handle_validate(
    ctx: &mut NativeCommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    let engine = &*ctx.engine;
    // Opt-in geometric targets first: a bad target is refused before any other work.
    let enabled = enabled(engine);
    let (targets, target_issues) = targets::evaluate(engine, &enabled, params)?;
    let inspect = scene_facts(engine)?;
    let facts = inspect_op(engine, "validate_facts", json!({}))?;
    let mut issues: Vec<Value> = Vec::new();

    let objects: Vec<&Value> = inspect["objects"]
        .as_array()
        .into_iter()
        .flatten()
        .collect();
    let kind_of = |name: &str| {
        objects
            .iter()
            .find(|row| row["name"] == name)
            .and_then(|row| row["type"].as_str())
    };
    match inspect["camera"].as_str() {
        None => push_issue(
            &mut issues,
            "error",
            "missing_camera",
            None,
            "Scene has no active camera; rendering will fail".to_string(),
        ),
        Some(camera) => {
            let kind = kind_of(camera);
            if kind != Some("CAMERA") {
                push_issue(
                    &mut issues,
                    "error",
                    "missing_camera",
                    Some(camera),
                    format!(
                        "Active camera '{camera}' is a {}, not a CAMERA object",
                        kind.unwrap_or("UNKNOWN")
                    ),
                );
            }
        }
    }

    let listed = |key: &str, name: &str| {
        facts[key]
            .as_array()
            .is_some_and(|names| names.iter().any(|listed| listed == name))
    };
    for row in &objects {
        let name = row["name"].as_str().unwrap_or("");
        let kind = row["type"].as_str().unwrap_or("");
        if kind == "LIGHT" && listed("zero_energy_lights", name) {
            push_issue(
                &mut issues,
                "warning",
                "zero_energy_light",
                Some(name),
                format!("Light '{name}' has energy 0 and contributes no light"),
            );
        }
        if kind == "MESH" && listed("empty_meshes", name) {
            push_issue(
                &mut issues,
                "warning",
                "empty_mesh",
                Some(name),
                format!("Mesh object '{name}' has no geometry"),
            );
        }
    }

    health::push_issues(engine, &enabled, &mut issues);
    issues.extend(target_issues);

    let resolution: Vec<i64> = inspect["resolution"]
        .as_array()
        .map(|values| values.iter().filter_map(Value::as_i64).collect())
        .unwrap_or_default();
    if resolution.len() == 3 && resolution.iter().any(|v| *v <= 0) {
        push_issue(
            &mut issues,
            "error",
            "invalid_resolution",
            None,
            format!(
                "Render resolution must be positive, got {}x{} at {}%",
                resolution[0], resolution[1], resolution[2]
            ),
        );
    }
    let engine_id = facts["engine"].as_str().unwrap_or("BLENDER_EEVEE");
    let samples = scene_samples(engine, engine_id);
    if samples <= 0 {
        push_issue(
            &mut issues,
            "error",
            "invalid_samples",
            None,
            format!("Render samples for engine '{engine_id}' must be positive, got {samples}"),
        );
    }

    let mut policy = Suppression::new(params);
    issues.retain(|issue| policy.keep(issue["code"].as_str().unwrap_or_default()));
    let count = |severity: &str| {
        issues
            .iter()
            .filter(|issue| issue["severity"] == severity)
            .count()
    };
    let (error_count, warning_count) = (count("error"), count("warning"));
    let mut out = json!({
        "ok": error_count == 0,
        "error_count": error_count,
        "warning_count": warning_count,
        "info_count": issues.len() - error_count - warning_count,
        "issues": issues,
    });
    policy.receipt(&mut out);
    if params.get("targets").is_some() {
        out["targets"] = Value::Array(targets);
    }
    Ok(out)
}

pub fn register(reg: &mut NativeRegistry) {
    reg.register("scene.validate", handle_validate);
}

#[cfg(test)]
mod tests {
    use super::super::inspect::drivers;
    use super::*;
    use crate::native_core_ops::testkit::Harness;
    use ba_data_abi::blend::Blend;
    use ba_core::dom::{Handle, Kind, NativeEngine};
    use ba_core::engine_abi::ErrorCode;

    /// A square of side `size` in the XY plane, centred on its origin and facing up.
    fn add_plane(h: &mut Harness, name: &str, size: f32, location: [f32; 3]) -> Handle {
        let mesh = h.engine.create(Kind::Mesh, name).expect("mesh");
        let object = h.engine.create_object(name, Some(mesh)).expect("object");
        let r = size / 2.0;
        h.engine
            .mesh_upload(
                name,
                &[-r, -r, 0.0, r, -r, 0.0, r, r, 0.0, -r, r, 0.0],
                &[0, 1, 2, 3],
                &[4],
                false,
            )
            .expect("upload");
        set_vector(h, name, "location", location);
        object
    }

    fn set_vector(h: &mut Harness, name: &str, property: &str, value: [f32; 3]) {
        h.engine
            .rna_set_f32_array(&format!("objects[\"{name}\"].{property}"), &value)
            .expect("vector");
    }

    /// Overwrite the start of a field in the stream itself: a file can carry values the
    /// engine's properties refuse to write.
    fn patch(h: &mut Harness, field: for<'a> fn(&'a Blend<'static>) -> &'a [u8], value: &[u8]) {
        let file = h.engine.document();
        let at = field(file).as_ptr() as usize - file.as_bytes().as_ptr() as usize;
        let mut stream = file.as_bytes().to_vec();
        stream[at..at + value.len()].copy_from_slice(value);
        h.engine = NativeEngine::from_bytes(&stream).expect("engine");
    }

    fn object(h: &Harness, name: &str) -> Handle {
        h.engine.find(Kind::Object, name).expect("object")
    }

    /// The issues with this code, in order.
    fn issues<'a>(out: &'a Value, code: &str) -> Vec<&'a Value> {
        out["issues"]
            .as_array()
            .expect("issues")
            .iter()
            .filter(|issue| issue["code"] == code)
            .collect()
    }

    fn codes(out: &Value) -> Vec<&str> {
        out["issues"]
            .as_array()
            .expect("issues")
            .iter()
            .filter_map(|issue| issue["code"].as_str())
            .collect()
    }

    #[test]
    fn the_factory_scene_has_no_errors() {
        let mut h = Harness::factory();
        let bytes = h.engine.document().as_bytes().to_vec();
        let out = h.ok("scene.validate", json!({}));
        assert_eq!(out["ok"], true);
        assert_eq!(out["error_count"], 0);
        assert_eq!(out["warning_count"], 0);
        // The factory cube carries no material: a fact, not a fault.
        assert_eq!(codes(&out), ["no_material"]);
        assert_eq!(out["info_count"], 1);
        assert_eq!(out["issues"][0]["severity"], "info");
        assert_eq!(out["issues"][0]["object"], "Cube");
        assert!(out.get("targets").is_none());
        assert!(out.get("suppressed_count").is_none());
        assert_eq!(h.engine.document().as_bytes(), bytes.as_slice());
        assert!(!h.state.dirty);
    }

    #[test]
    fn a_material_clears_no_material() {
        let mut h = Harness::factory();
        let material = h.engine.create(Kind::Material, "Paint").expect("material");
        let cube = object(&h, "Cube");
        h.engine.append_material(cube, material).expect("slot");
        let out = h.ok("scene.validate", json!({}));
        assert_eq!(codes(&out), [""; 0]);
        assert_eq!(out["info_count"], 0);
        // Hidden from renders, an object without a material is not reported either.
        let mut h = Harness::factory();
        h.engine
            .rna_set_bool("objects[\"Cube\"].hide_render", true)
            .expect("hide");
        assert_eq!(codes(&h.ok("scene.validate", json!({}))), [""; 0]);
    }

    #[test]
    fn a_missing_or_wrong_camera_is_an_error() {
        let mut h = Harness::factory();
        let scene = h.engine.active_scene().expect("scene");
        h.engine.set_ptr(scene, "camera", None).expect("clear");
        let out = h.ok("scene.validate", json!({}));
        assert_eq!(out["ok"], false);
        assert_eq!(out["error_count"], 1);
        let issue = issues(&out, "missing_camera")[0];
        assert_eq!(issue["severity"], "error");
        assert_eq!(issue["object"], Value::Null);
        assert_eq!(
            issue["message"],
            "Scene has no active camera; rendering will fail"
        );

        let cube = object(&h, "Cube");
        h.engine.set_ptr(scene, "camera", Some(cube)).expect("set");
        let out = h.ok("scene.validate", json!({}));
        let issue = issues(&out, "missing_camera")[0];
        assert_eq!(issue["object"], "Cube");
        assert_eq!(
            issue["message"],
            "Active camera 'Cube' is a MESH, not a CAMERA object"
        );
    }

    #[test]
    fn dark_lights_and_empty_meshes_are_warnings() {
        let mut h = Harness::factory();
        h.engine
            .rna_set_f64("lights[\"Light\"].energy", 0.0)
            .expect("energy");
        let mesh = h.engine.create(Kind::Mesh, "Husk").expect("mesh");
        h.engine.create_object("Husk", Some(mesh)).expect("object");
        let out = h.ok("scene.validate", json!({}));
        assert_eq!(out["ok"], true);
        assert_eq!(out["warning_count"], 2);
        let light = issues(&out, "zero_energy_light")[0];
        assert_eq!(light["severity"], "warning");
        assert_eq!(light["object"], "Light");
        assert_eq!(
            light["message"],
            "Light 'Light' has energy 0 and contributes no light"
        );
        let husk = issues(&out, "empty_mesh")[0];
        assert_eq!(husk["severity"], "warning");
        assert_eq!(husk["object"], "Husk");
        // Without faces there is no surface to miss a material on.
        assert_eq!(issues(&out, "no_material").len(), 1);
    }

    #[test]
    fn zero_scale_names_the_static_axes() {
        let mut h = Harness::factory();
        set_vector(&mut h, "Cube", "scale", [1.0, 0.0, 0.0]);
        h.engine.create_object("Flat", None).expect("empty");
        set_vector(&mut h, "Flat", "scale", [0.0, 2.0, 2.0]);
        let out = h.ok("scene.validate", json!({}));
        assert_eq!(out["ok"], true);
        let found = issues(&out, "zero_scale");
        assert_eq!(found.len(), 2);
        assert!(found.iter().all(|issue| issue["severity"] == "info"));
        assert_eq!(found[0]["object"], "Cube");
        assert!(
            found[0]["message"]
                .as_str()
                .expect("message")
                .starts_with("Object 'Cube' has zero scale on axis Y,Z.")
        );
        assert_eq!(found[1]["object"], "Flat");
        assert_eq!(
            out["info_count"],
            out["issues"].as_array().expect("issues").len()
        );
    }

    #[test]
    fn a_keyed_scale_axis_is_not_a_static_zero() {
        let mut h = Harness::factory();
        set_vector(&mut h, "Cube", "scale", [0.0, 0.0, 1.0]);
        let cube = object(&h, "Cube");
        h.engine
            .keyframe_insert(cube, "scale", 0, Some(1.0))
            .expect("key");
        let out = h.ok("scene.validate", json!({}));
        let found = issues(&out, "zero_scale");
        assert_eq!(found.len(), 1);
        assert!(
            found[0]["message"]
                .as_str()
                .expect("message")
                .contains("zero scale on axis Y.")
        );
    }

    #[test]
    fn render_settings_must_be_positive() {
        let mut h = Harness::factory();
        fn scene_field<'a>(file: &'a Blend<'static>, field: &str) -> &'a [u8] {
            let scene = file.ids("SC").next().expect("scene");
            scene.field(field).expect("field").bytes()
        }
        patch(
            &mut h,
            |file| scene_field(file, "r.xsch"),
            &0i32.to_le_bytes(),
        );
        patch(
            &mut h,
            |file| scene_field(file, "eevee.taa_render_samples"),
            &0i32.to_le_bytes(),
        );
        let out = h.ok("scene.validate", json!({}));
        assert_eq!(out["ok"], false);
        assert_eq!(out["error_count"], 2);
        assert_eq!(
            issues(&out, "invalid_resolution")[0]["message"],
            "Render resolution must be positive, got 0x1080 at 100%"
        );
        assert_eq!(
            issues(&out, "invalid_samples")[0]["message"],
            "Render samples for engine 'BLENDER_EEVEE' must be positive, got 0"
        );
    }

    #[test]
    fn a_missing_image_file_is_a_warning() {
        let mut h = Harness::factory();
        let image = h.engine.create(Kind::Image, "Label").expect("image");
        let gone = h.path("label.png");
        h.engine.set_image_filepath(image, &gone).expect("path");
        let out = h.ok("scene.validate", json!({}));
        let issue = issues(&out, "missing_image")[0];
        assert_eq!(issue["severity"], "warning");
        assert_eq!(issue["object"], "Label");
        assert_eq!(
            issue["message"],
            format!("Image 'Label' points to a missing file (file_not_found): {gone}")
        );
        // An empty file is no image; a real one is fine.
        std::fs::write(&gone, b"").expect("write");
        let out = h.ok("scene.validate", json!({}));
        assert!(
            issues(&out, "missing_image")[0]["message"]
                .as_str()
                .expect("message")
                .contains("(not_a_file)")
        );
        std::fs::write(&gone, b"png").expect("write");
        assert!(issues(&h.ok("scene.validate", json!({})), "missing_image").is_empty());
    }

    #[test]
    fn a_driver_without_a_target_is_invalid() {
        let mut h = Harness::factory();
        let cube = object(&h, "Cube");
        let curve = h.engine.driver_add(cube, "location", 2).expect("driver")[0];
        let variable = h
            .engine
            .driver_variable_add(curve, "lift")
            .expect("variable");
        let out = h.ok("scene.validate", json!({}));
        assert_eq!(out["ok"], false);
        let issue = issues(&out, "invalid_driver")[0];
        assert_eq!(issue["severity"], "error");
        assert_eq!(issue["object"], "Cube");
        assert_eq!(
            issue["message"],
            "Driver Cube.location[2] is invalid (invalid_target: variable 'lift' has no \
             target datablock): \"\""
        );
        assert_eq!(
            issue["fix_hint"],
            "Repair objects[\"Cube\"].animation_data.drivers[0].driver.variables[0].targets[0] \
             from script.run (the D/C binding), then run scene.validate."
        );
        assert!(issue.get("driver_blocked").is_none());

        // Pointed at a property of the light, the driver is whole again.
        let light = object(&h, "Light");
        h.engine
            .driver_set_target(variable, 0, Some(light), "location[2]")
            .expect("target");
        let out = h.ok("scene.validate", json!({}));
        assert!(issues(&out, "invalid_driver").is_empty());
        assert_eq!(out["ok"], true);
    }

    #[test]
    fn a_parent_and_a_constraint_can_close_a_loop() {
        let mut h = Harness::factory();
        let cube = object(&h, "Cube");
        let light = object(&h, "Light");
        h.engine
            .set_ptr(light, "parent", Some(cube))
            .expect("parent");
        let follow = h
            .engine
            .create_constraint(cube, "COPY_LOCATION", "Follow")
            .expect("constraint");
        h.engine
            .set_ptr(follow, "target", Some(light))
            .expect("target");
        let out = h.ok("scene.validate", json!({}));
        assert_eq!(out["ok"], true, "a loop is a warning");
        let found = issues(&out, "dependency_cycle");
        assert_eq!(found.len(), 1);
        assert_eq!(found[0]["severity"], "warning");
        let message = found[0]["message"].as_str().expect("message");
        assert!(
            message.starts_with("Dependency cycle between "),
            "{message}"
        );
        assert!(message.contains("Cube/TRANSFORM") && message.contains("Light/TRANSFORM"));
        // A parent alone is a chain, not a loop.
        h.engine.remove_constraint(cube, follow).expect("remove");
        assert!(issues(&h.ok("scene.validate", json!({})), "dependency_cycle").is_empty());
    }

    #[test]
    fn suppression_and_the_geometry_profile_leave_codes_out() {
        let mut h = Harness::factory();
        set_vector(&mut h, "Cube", "scale", [1.0, 1.0, 0.0]);
        let image = h.engine.create(Kind::Image, "Label").expect("image");
        let gone = h.path("label.png");
        h.engine.set_image_filepath(image, &gone).expect("path");
        let all = h.ok("scene.validate", json!({}));
        assert_eq!(codes(&all), ["missing_image", "no_material", "zero_scale"]);

        let quiet = h.ok(
            "scene.validate",
            json!({"suppress": ["missing_texture", "zero_scale", "empty_mesh"]}),
        );
        assert_eq!(codes(&quiet), ["no_material"]);
        assert_eq!(quiet["warning_count"], 0);
        assert_eq!(quiet["info_count"], 1);
        assert_eq!(quiet["suppressed_count"], 2);
        assert_eq!(
            quiet["suppressed_codes"],
            json!(["missing_image", "zero_scale"])
        );

        let geometry = h.ok("scene.validate", json!({"profile": "geometry_only"}));
        assert_eq!(codes(&geometry), ["zero_scale"]);
        assert_eq!(geometry["suppressed_count"], 2);
        assert_eq!(
            geometry["suppressed_codes"],
            json!(["missing_image", "no_material"])
        );
        let default = h.ok(
            "scene.validate",
            json!({"profile": "default", "suppress": []}),
        );
        assert_eq!(default["issues"], all["issues"]);
        assert_eq!(default["suppressed_count"], 0);

        // A suppressed error no longer fails the scene.
        let scene = h.engine.active_scene().expect("scene");
        h.engine.set_ptr(scene, "camera", None).expect("clear");
        let out = h.ok("scene.validate", json!({"suppress": ["missing_camera"]}));
        assert_eq!(out["ok"], true);
        assert_eq!(out["error_count"], 0);
    }

    #[test]
    fn support_targets_measure_resting_floating_and_sinking() {
        let mut h = Harness::factory();
        add_plane(&mut h, "Floor", 10.0, [0.0, 0.0, -1.0]);
        let out = h.ok(
            "scene.validate",
            json!({"targets": [{"subject": "Cube", "support": "Floor"}]}),
        );
        let target = &out["targets"][0];
        assert_eq!(target["subject"], "Cube");
        assert_eq!(target["support"], "Floor");
        assert_eq!(target["state"], "resting");
        assert_eq!(target["tolerance"], 0.001);
        assert_eq!(target["clearance"], 0.0);
        assert_eq!(target["penetration"], 0.0);
        assert_eq!(target["support_hit_ratio"], 1.0);
        assert_eq!(target["contact_ratio"], 1.0);
        assert_eq!(target["unpaired"], 0);
        assert!(target["samples"].as_u64().expect("samples") >= 81);
        assert!(issues(&out, "support_gap").is_empty());

        set_vector(&mut h, "Floor", "location", [0.0, 0.0, -1.5]);
        let out = h.ok(
            "scene.validate",
            json!({"targets": [{"subject": "Cube", "support": "Floor"}]}),
        );
        assert_eq!(out["targets"][0]["state"], "floating");
        assert_eq!(out["targets"][0]["clearance"], 0.5);
        let gap = issues(&out, "support_gap")[0];
        assert_eq!(gap["severity"], "warning");
        assert_eq!(gap["message"], "'Cube' floats 0.5 above 'Floor'");
        // Within a generous tolerance the same gap is resting.
        let loose = h.ok(
            "scene.validate",
            json!({"targets": [{"subject": "Cube", "support": "Floor", "tolerance": 0.6}]}),
        );
        assert_eq!(loose["targets"][0]["state"], "resting");

        set_vector(&mut h, "Floor", "location", [0.0, 0.0, -0.75]);
        let out = h.ok(
            "scene.validate",
            json!({"targets": [{"subject": "Cube", "support": "Floor"}]}),
        );
        assert_eq!(out["targets"][0]["state"], "penetrating");
        assert_eq!(out["targets"][0]["penetration"], 0.25);
        assert_eq!(
            issues(&out, "support_penetration")[0]["message"],
            "'Cube' sinks 0.25 into 'Floor'"
        );
        assert_eq!(out["ok"], true, "target issues are warnings");
    }

    #[test]
    fn light_targets_report_reach_and_blockers() {
        let mut h = Harness::factory();
        let out = h.ok(
            "scene.validate",
            json!({"targets": [{"subject": "Cube", "light": "Light"}]}),
        );
        let target = &out["targets"][0];
        assert_eq!(target["light"], "Light");
        assert_eq!(target["type"], "POINT");
        assert_eq!(target["state"], "measured");
        assert_eq!(target["unblocked_ratio"], 1.0);
        assert_eq!(target["blockers"], json!([]));
        assert!(target["samples"].as_u64().expect("samples") > 0);

        // A wide sheet between the light (z 4) and the cube (top at z 1) blocks every line.
        add_plane(&mut h, "Shade", 40.0, [0.0, 0.0, 2.5]);
        let out = h.ok(
            "scene.validate",
            json!({"targets": [{"subject": "Cube", "light": "Light"}]}),
        );
        let target = &out["targets"][0];
        assert_eq!(target["state"], "measured");
        assert_eq!(target["unblocked_ratio"], 0.0);
        assert_eq!(target["blockers"], json!([{"name": "Shade", "ratio": 1.0}]));
        let blocked = issues(&out, "light_blocked")[0];
        assert_eq!(blocked["severity"], "warning");
        assert_eq!(
            blocked["message"],
            "Every sampled line from 'Light' to 'Cube' is blocked"
        );
    }

    #[test]
    fn a_target_that_cannot_be_measured_is_unknown() {
        let mut h = Harness::factory();
        add_plane(&mut h, "Floor", 10.0, [0.0, 0.0, -1.0]);
        h.engine
            .rna_set_bool("objects[\"Floor\"].hide_render", true)
            .expect("hide");
        let out = h.ok(
            "scene.validate",
            json!({"targets": [
                {"subject": "Camera", "support": "Cube"},
                {"subject": "Cube", "support": "Floor"},
                {"subject": "Light", "light": "Light"},
            ]}),
        );
        let targets = out["targets"].as_array().expect("targets");
        assert_eq!(targets.len(), 3);
        assert_eq!(targets[0]["state"], "unknown");
        assert_eq!(targets[0]["reasons"], json!(["subject:not_a_mesh"]));
        assert_eq!(targets[1]["reasons"], json!(["support:not_rendered"]));
        assert_eq!(targets[2]["reasons"], json!(["subject:not_a_mesh"]));
        let unknown = issues(&out, "target_unknown");
        assert_eq!(unknown.len(), 3);
        assert!(unknown.iter().all(|issue| issue["severity"] == "info"));
        assert_eq!(
            unknown[0]["message"],
            "Target on 'Camera' is unknown: subject:not_a_mesh"
        );
        // No targets asked for: an empty list is still reported.
        let none = h.ok("scene.validate", json!({"targets": []}));
        assert_eq!(none["targets"], json!([]));
    }

    #[test]
    fn a_bad_target_is_refused_before_any_check() {
        let mut h = Harness::factory();
        let err = h.err(
            "scene.validate",
            json!({"targets": [{"subject": "Cube", "support": "Table"}]}),
        );
        assert_eq!(err.code, ErrorCode::NotFound);
        assert_eq!(err.message, "params.targets[0]: no object named 'Table'");
        let err = h.err(
            "scene.validate",
            json!({"targets": [{"subject": "Cube", "light": "Camera"}]}),
        );
        assert_eq!(err.code, ErrorCode::ValidationError);
        assert_eq!(
            err.message,
            "params.targets[0]: 'Camera' is not a LIGHT object"
        );
        let err = h.err(
            "scene.validate",
            json!({"targets": [{"subject": "Cube", "support": "Cube", "light": "Light"}]}),
        );
        assert_eq!(err.code, ErrorCode::ValidationError);
        assert_eq!(
            err.message,
            "params.targets[0]: give exactly one of support or light"
        );
        let err = h.err(
            "scene.validate",
            json!({"targets": [{"subject": "Cube", "light": "Light", "tolerance": 0.1}]}),
        );
        assert_eq!(
            err.message,
            "params.targets[0]: tolerance applies to support only"
        );
        let err = h.err("scene.validate", json!({"targets": [{"subject": "Cube"}]}));
        assert_eq!(err.code, ErrorCode::ValidationError);
    }

    #[test]
    fn a_driver_that_needs_an_interpreter_is_blocked() {
        let mut h = Harness::factory();
        let cube = object(&h, "Cube");
        h.engine.driver_add(cube, "location", 0).expect("driver");
        // The engine refuses to write such an expression; a file from elsewhere carries one.
        fn expression<'a>(file: &'a Blend<'static>) -> &'a [u8] {
            let cube = file
                .objects()
                .find(|object| object.name == "Cube")
                .expect("cube");
            file.get(cube.old)
                .and_then(|cube| cube.follow("adt"))
                .and_then(|adt| adt.list("drivers").next())
                .and_then(|curve| curve.follow("driver"))
                .and_then(|driver| driver.field("expression"))
                .expect("expression")
                .bytes()
        }
        patch(&mut h, expression, b"len([1, 2])\0");
        let out = h.ok("scene.validate", json!({}));
        assert_eq!(out["ok"], false);
        let issue = issues(&out, "invalid_driver")[0];
        assert_eq!(
            issue["message"],
            "Driver Cube.location[0] is invalid (python_blocked): \"len([1, 2])\""
        );
        assert_eq!(
            issue["driver_blocked"],
            json!({"reason": "python_blocked", "evaluates_to": 0})
        );
        assert!(issue["fix_hint"].as_str().expect("hint").starts_with(
            "Rewrite objects[\"Cube\"].animation_data.drivers[0].driver's expression"
        ));
        // A simple expression runs natively.
        patch(&mut h, expression, b"2 * frame\0\0\0");
        assert!(issues(&h.ok("scene.validate", json!({})), "invalid_driver").is_empty());
    }

    #[test]
    fn a_compositor_tree_no_render_runs_is_reported() {
        let mut h = Harness::factory();
        let tree = h
            .engine
            .create(Kind::ShaderNodeTree, "Grade")
            .expect("tree");
        let info = h
            .engine
            .create_node(tree, "CompositorNodeImageInfo", "Info")
            .expect("node");
        let viewer = h
            .engine
            .create_node(tree, "CompositorNodeViewer", "Viewer")
            .expect("node");
        h.engine
            .create_input_socket(info, "NodeSocketColor", "Image", "Image")
            .expect("socket");
        let size = h
            .engine
            .create_output_socket(info, "NodeSocketVector", "Dimensions", "Dimensions")
            .expect("socket");
        let shown = h
            .engine
            .create_input_socket(viewer, "NodeSocketColor", "Image", "Image")
            .expect("socket");
        h.engine
            .create_link(tree, info, size, viewer, shown)
            .expect("link");
        // A shader tree is none of the compositor's business.
        assert!(issues(&h.ok("scene.validate", json!({})), "compositor_unbound").is_empty());
        fn tree_type<'a>(file: &'a Blend<'static>) -> &'a [u8] {
            file.ids("NT")
                .find(|tree| tree.id_name() == "Grade")
                .and_then(|tree| tree.field("type"))
                .expect("type")
                .bytes()
        }
        patch(&mut h, tree_type, &1i32.to_le_bytes());
        let out = h.ok("scene.validate", json!({}));
        let issue = issues(&out, "compositor_unbound")[0];
        assert_eq!(issue["severity"], "warning");
        assert_eq!(issue["object"], "Grade");
        assert_eq!(
            issue["fix_hint"],
            "Set {\"compositing_node_group\":\"Grade\"} on the scene from script.run (the D/C \
             binding), then run scene.validate."
        );

        // Bound to the scene, its unlinked Image input flattens the output it feeds.
        let scene = h.engine.active_scene().expect("scene");
        let tree = h.engine.find(Kind::ShaderNodeTree, "Grade").expect("tree");
        h.engine
            .set_ptr(scene, "compositing_node_group", Some(tree))
            .expect("bind");
        let out = h.ok("scene.validate", json!({}));
        assert!(issues(&out, "compositor_unbound").is_empty());
        let issue = issues(&out, "compositor_unlinked_image_input")[0];
        assert_eq!(issue["object"], "Info");
        assert_eq!(
            issue["message"],
            "Compositor node 'Info' (CompositorNodeImageInfo) in tree 'Grade' has no Image \
             input linked; outputs are flat constants"
        );

        // With compositing off the bound tree is skipped as a whole.
        fn scene_mode<'a>(file: &'a Blend<'static>) -> &'a [u8] {
            file.ids("SC")
                .next()
                .and_then(|scene| scene.field("r.scemode"))
                .expect("mode")
                .bytes()
        }
        let mode = i32::from_le_bytes(
            scene_mode(h.engine.document())[..4]
                .try_into()
                .expect("int"),
        );
        patch(&mut h, scene_mode, &(mode & !(1 << 6)).to_le_bytes());
        let out = h.ok("scene.validate", json!({}));
        assert!(issues(&out, "compositor_unlinked_image_input").is_empty());
        let issue = issues(&out, "compositor_disabled")[0];
        assert_eq!(issue["object"], "Grade");
        assert_eq!(
            issue["message"],
            "Compositor node tree 'Grade' is bound but compositing is off for renders"
        );
    }

    #[test]
    fn each_light_type_adds_its_own_evidence() {
        let mut h = Harness::factory();
        let target = json!({"targets": [{"subject": "Cube", "light": "Light"}]});
        let set = |h: &mut Harness, kind: &str| {
            h.engine
                .rna_set_str("lights[\"Light\"].type", kind)
                .expect("type");
        };
        set(&mut h, "SUN");
        let sun = h.ok("scene.validate", target.clone())["targets"][0].clone();
        assert_eq!(sun["type"], "SUN");
        assert_eq!(sun["state"], "measured");
        assert_eq!(sun["samples"], 81);
        // An unrotated light points straight down: the cube's top faces it squarely.
        assert_eq!(sun["direction"][2], -1.0);
        assert_eq!(sun["elevation_deg"], 90.0);
        assert_eq!(sun["facing_ratio"], 1.0);
        assert_eq!(
            sun["incidence_deg"],
            json!({"min": 0.0, "mean": 0.0, "max": 0.0})
        );

        set(&mut h, "SPOT");
        let spot = h.ok("scene.validate", target.clone())["targets"][0].clone();
        assert_eq!(spot["type"], "SPOT");
        assert_eq!(spot["cone_half_angle_deg"], 37.499999);
        assert_eq!(spot["blend"], 0.15);
        assert_eq!(spot["in_cone_ratio"], 0.5);
        assert!(spot["full_ratio"].as_f64().expect("ratio") < 0.5);
        assert_eq!(spot["axis_to_subject_deg"], 35.26439);

        set(&mut h, "AREA");
        let area = h.ok("scene.validate", target.clone())["targets"][0].clone();
        assert_eq!(area["type"], "AREA");
        assert_eq!(area["emitting_side"], "front");
        assert_eq!(area["facing_ratio"], 1.0);
        assert_eq!(area["in_spread_ratio"], 1.0);

        // Turned over, the area light faces away and a spot's cone misses the cube.
        set_vector(
            &mut h,
            "Light",
            "rotation_euler",
            [std::f32::consts::PI, 0.0, 0.0],
        );
        let out = h.ok("scene.validate", target.clone());
        assert_eq!(out["targets"][0]["emitting_side"], "back");
        assert_eq!(issues(&out, "light_faces_away")[0]["severity"], "warning");
        set(&mut h, "SPOT");
        let out = h.ok("scene.validate", target);
        assert_eq!(out["targets"][0]["in_cone_ratio"], 0.0);
        assert_eq!(
            issues(&out, "light_misses_subject")[0]["message"],
            "Spot 'Light' cone covers none of 'Cube'"
        );
    }

    #[test]
    fn an_open_subject_and_a_missing_support_are_unknown() {
        let mut h = Harness::factory();
        add_plane(&mut h, "Sheet", 1.0, [0.0, 0.0, 3.0]);
        add_plane(&mut h, "Aside", 1.0, [20.0, 0.0, -3.0]);
        let out = h.ok(
            "scene.validate",
            json!({"targets": [
                {"subject": "Sheet", "support": "Cube"},
                {"subject": "Cube", "support": "Aside"},
            ]}),
        );
        // One face has no underside to pair with: every ray is left out.
        let sheet = &out["targets"][0];
        assert_eq!(sheet["state"], "unknown");
        assert_eq!(sheet["reasons"], json!(["subject:open_mesh"]));
        assert_eq!(sheet["unpaired"], sheet["samples"]);
        let aside = &out["targets"][1];
        assert_eq!(aside["state"], "unknown");
        assert_eq!(aside["reasons"], json!(["support_not_below"]));
        assert_eq!(aside["support_hits"], 0);
    }

    #[test]
    fn modifiers_loop_only_when_two_objects_read_each_other() {
        let mut h = Harness::factory();
        let floor = add_plane(&mut h, "Floor", 4.0, [0.0, 0.0, -1.0]);
        let cube = object(&h, "Cube");
        h.engine
            .set_ptr(floor, "parent", Some(cube))
            .expect("parent");
        let cut = h
            .engine
            .create_modifier(cube, "BOOLEAN", "Cut")
            .expect("modifier");
        h.engine
            .set_ptr(cut, "object", Some(floor))
            .expect("operand");
        // The cube's shape reads its child; the child only follows the cube's transform.
        let bytes = h.engine.document().as_bytes().to_vec();
        let out = h.ok(
            "scene.validate",
            json!({"targets": [{"subject": "Cube", "light": "Light"}]}),
        );
        assert!(issues(&out, "dependency_cycle").is_empty());
        assert_eq!(h.engine.document().as_bytes(), bytes.as_slice());

        let back = h
            .engine
            .create_modifier(floor, "BOOLEAN", "Back")
            .expect("modifier");
        h.engine
            .set_ptr(back, "object", Some(cube))
            .expect("operand");
        let out = h.ok("scene.validate", json!({}));
        let found = issues(&out, "dependency_cycle");
        assert_eq!(found.len(), 1);
        let message = found[0]["message"].as_str().expect("message");
        assert!(
            message.contains("Cube/GEOMETRY") && message.contains("Floor/GEOMETRY"),
            "{message}"
        );
    }

    /// The first target of the first variable of the object's driver at `position`.
    fn driver_target<'a>(file: &'a Blend<'static>, name: &str, position: usize) -> Record<'a> {
        let (_, _, driver) = driver_at(file, name, position);
        drivers::targets(drivers::variables(driver)[0])[0]
    }

    fn driver_at<'a>(
        file: &'a Blend<'static>,
        name: &str,
        position: usize,
    ) -> (usize, Record<'a>, Record<'a>) {
        let object = file
            .ids("OB")
            .find(|object| object.id_name() == name)
            .expect("object");
        let found = drivers::drivers(object).nth(position);
        found.expect("driver")
    }

    /// Cube.location[2] driven by its own "lift" property, through a variable of that name.
    fn lift_driver(h: &mut Harness, path: &str) {
        let cube = object(h, "Cube");
        h.engine
            .idprop_set(cube, "lift", json!(0.5))
            .expect("property");
        let curve = h.engine.driver_add(cube, "location", 2).expect("driver")[0];
        let variable = h
            .engine
            .driver_variable_add(curve, "lift")
            .expect("variable");
        h.engine
            .driver_set_target(variable, 0, Some(cube), path)
            .expect("target");
        h.engine
            .driver_set_expression(curve, "lift * 2 + 1")
            .expect("expression");
    }

    #[test]
    fn a_target_path_is_resolved_against_the_document() {
        let mut h = Harness::factory();
        lift_driver(&mut h, "[\"lfit\"]");
        let out = h.ok("scene.validate", json!({}));
        assert_eq!(out["ok"], false);
        let found = issues(&out, "invalid_driver");
        assert_eq!(found.len(), 1);
        assert_eq!(
            found[0]["message"],
            "Driver Cube.location[2] is invalid (invalid_target: variable 'lift' targets \
             Cube[\"lfit\"], which does not resolve): \"lift * 2 + 1\""
        );
        assert!(found[0]["fix_hint"].as_str().expect("hint").contains(
            "objects[\"Cube\"].animation_data.drivers[0].driver.variables[0].targets[0]"
        ));
        // An element of a property that is no array, and a property of the wrong datablock,
        // do not resolve either; a property the object has does.
        for (path, valid) in [
            ("[\"lift\"][3]", false),
            ("[\"lift\"]", true),
            ("location[2]", true),
            ("modifiers[\"Gone\"].strength", false),
        ] {
            let mut h = Harness::factory();
            lift_driver(&mut h, path);
            let out = h.ok("scene.validate", json!({}));
            assert_eq!(issues(&out, "invalid_driver").is_empty(), valid, "{path}");
        }
    }

    #[test]
    fn stored_validity_flags_do_not_condemn_a_driver_that_resolves() {
        let mut h = Harness::factory();
        lift_driver(&mut h, "[\"lift\"]");
        // What a file keeps from the last time another program evaluated the driver, before
        // it was repaired: the target, the variable and the driver marked invalid.
        fn target_flag<'a>(file: &'a Blend<'static>) -> &'a [u8] {
            let target = driver_target(file, "Cube", 0);
            target.field("flag").expect("flag").bytes()
        }
        fn variable_flag<'a>(file: &'a Blend<'static>) -> &'a [u8] {
            let driver = driver_at(file, "Cube", 0).2;
            let variable = drivers::variables(driver)[0];
            variable.field("flag").expect("flag").bytes()
        }
        fn driver_flag<'a>(file: &'a Blend<'static>) -> &'a [u8] {
            let driver = driver_at(file, "Cube", 0).2;
            driver.field("flag").expect("flag").bytes()
        }
        patch(&mut h, target_flag, &16i16.to_le_bytes());
        patch(&mut h, variable_flag, &1i16.to_le_bytes());
        patch(&mut h, driver_flag, &129i32.to_le_bytes());
        let out = h.ok("scene.validate", json!({}));
        assert!(issues(&out, "invalid_driver").is_empty());
        assert_eq!(out["ok"], true);
        let listed = h.ok("scene.object_inspect", json!({"name": "Cube"}));
        assert_eq!(listed["drivers"][0]["is_valid"], true);
    }

    #[test]
    fn a_driver_needs_its_bone_its_datablock_its_index_and_a_name() {
        let transform = |h: &mut Harness| {
            let cube = object(h, "Cube");
            let curve = h.engine.driver_add(cube, "location", 2).expect("driver")[0];
            let variable = h.engine.driver_variable_add(curve, "rx").expect("variable");
            h.engine
                .driver_set_variable_type(variable, drivers::TRANSFORMS as i32)
                .expect("type");
            h.engine
                .driver_set_target_id(variable, 0, Some(cube))
                .expect("target");
            h.engine
                .driver_set_expression(curve, "rx")
                .expect("expression");
        };
        let message = |h: &mut Harness| {
            let out = h.ok("scene.validate", json!({}));
            let found = issues(&out, "invalid_driver");
            assert_eq!(found.len(), 1, "{out:#}");
            found[0]["message"].as_str().expect("message").to_string()
        };
        let mut h = Harness::factory();
        transform(&mut h);
        assert!(issues(&h.ok("scene.validate", json!({})), "invalid_driver").is_empty());

        // A bone of an object that has none.
        fn bone<'a>(file: &'a Blend<'static>) -> &'a [u8] {
            let target = driver_target(file, "Cube", 0);
            target.field("pchan_name").expect("bone").bytes()
        }
        patch(&mut h, bone, b"Nope\0");
        assert_eq!(
            message(&mut h),
            "Driver Cube.location[2] is invalid (invalid_target: variable 'rx' targets Cube \
             bone 'Nope', which does not resolve): \"rx\""
        );

        // A pointer to a datablock the file does not hold.
        let mut h = Harness::factory();
        transform(&mut h);
        fn id<'a>(file: &'a Blend<'static>) -> &'a [u8] {
            let target = driver_target(file, "Cube", 0);
            target.field("id").expect("id").bytes()
        }
        patch(&mut h, id, &0x1234_5678u64.to_le_bytes());
        assert_eq!(
            message(&mut h),
            "Driver Cube.location[2] is invalid (invalid_target: variable 'rx' has no target \
             datablock): \"rx\""
        );

        // An element the driven property does not have.
        let mut h = Harness::factory();
        transform(&mut h);
        fn index<'a>(file: &'a Blend<'static>) -> &'a [u8] {
            let curve = driver_at(file, "Cube", 0).1;
            curve.field("array_index").expect("index").bytes()
        }
        patch(&mut h, index, &7i32.to_le_bytes());
        assert_eq!(
            message(&mut h),
            "Driver Cube.location[7] is invalid (invalid_array_index): \"rx\""
        );
        let out = h.ok("scene.validate", json!({}));
        assert_eq!(
            issues(&out, "invalid_driver")[0]["fix_hint"],
            "Repair objects[\"Cube\"].animation_data.drivers[0] from script.run (the D/C \
             binding), then run scene.validate."
        );

        // A variable whose name is no identifier.
        let mut h = Harness::factory();
        transform(&mut h);
        fn name<'a>(file: &'a Blend<'static>) -> &'a [u8] {
            let driver = driver_at(file, "Cube", 0).2;
            let variable = drivers::variables(driver)[0];
            variable.field("name").expect("name").bytes()
        }
        patch(&mut h, name, b"2x\0");
        // The expression no longer knows its variable; a sum of the variables still reads it.
        assert!(message(&mut h).contains("(python_blocked)"));
        fn kind<'a>(file: &'a Blend<'static>) -> &'a [u8] {
            let driver = driver_at(file, "Cube", 0).2;
            driver.field("type").expect("type").bytes()
        }
        patch(&mut h, kind, &2i32.to_le_bytes());
        assert_eq!(
            message(&mut h),
            "Driver Cube.location[2] is invalid (invalid_variable (variable '2x'))"
        );
    }

    /// Floor and Shade live only in a child collection, "Cutters": a floor under the cube
    /// and a sheet between the cube and the light.
    fn cutters() -> Harness {
        let mut h = Harness::factory();
        let floor = add_plane(&mut h, "Floor", 10.0, [0.0, 0.0, -1.0]);
        let shade = add_plane(&mut h, "Shade", 40.0, [0.0, 0.0, 2.5]);
        let scene = h.engine.active_scene().expect("scene");
        let master = h
            .engine
            .ptr(scene, "master_collection")
            .expect("master")
            .expect("master collection");
        let cutters = h
            .engine
            .create(Kind::Collection, "Cutters")
            .expect("collection");
        h.engine.link_child(master, cutters).expect("child");
        for object in [floor, shade] {
            h.engine.link_object(cutters, object).expect("link");
            h.engine.unlink_object(master, object).expect("unlink");
        }
        h
    }

    fn cutter_targets(h: &mut Harness) -> Value {
        h.ok(
            "scene.validate",
            json!({"targets": [
                {"subject": "Cube", "support": "Floor"},
                {"subject": "Cube", "light": "Light"},
                {"subject": "Floor", "support": "Cube"},
            ]}),
        )
    }

    #[test]
    fn a_collection_hidden_from_renders_takes_its_objects_out() {
        let mut h = cutters();
        // In a collection that renders, the floor supports and the sheet blocks, and both
        // lack a material.
        let out = cutter_targets(&mut h);
        assert_eq!(out["targets"][0]["state"], "resting");
        assert_eq!(out["targets"][1]["unblocked_ratio"], 0.0);
        assert_eq!(issues(&out, "no_material").len(), 3);

        let hidden = |out: &Value| {
            assert_eq!(out["targets"][0]["state"], "unknown");
            assert_eq!(
                out["targets"][0]["reasons"],
                json!(["support:not_rendered"])
            );
            assert_eq!(out["targets"][1]["state"], "measured");
            assert_eq!(out["targets"][1]["unblocked_ratio"], 1.0);
            assert_eq!(out["targets"][1]["blockers"], json!([]));
            assert_eq!(
                out["targets"][2]["reasons"],
                json!(["subject:not_rendered"])
            );
            let bare = issues(out, "no_material");
            assert_eq!(bare.len(), 1);
            assert_eq!(bare[0]["object"], "Cube");
        };
        let collection = h.engine.find(Kind::Collection, "Cutters").expect("cutters");
        h.engine
            .set_json(collection, "hide_render", json!(true))
            .expect("hide");
        hidden(&cutter_targets(&mut h));

        // Excluded from the view layer instead, the collection is out all the same.
        let mut h = cutters();
        fn layer_flag<'a>(file: &'a Blend<'static>) -> &'a [u8] {
            let scene = file.ids("SC").next().expect("scene");
            let root = scene
                .list("view_layers")
                .next()
                .and_then(|layer| layer.list("layer_collections").next())
                .expect("root");
            let child = root.list("layer_collections").next().expect("child");
            child.field("flag").expect("flag").bytes()
        }
        patch(&mut h, layer_flag, &16i16.to_le_bytes());
        hidden(&cutter_targets(&mut h));
    }

    #[test]
    fn a_light_scaled_to_nothing_shines_nowhere() {
        let mut h = Harness::factory();
        set_vector(&mut h, "Light", "rotation_euler", [0.5, 0.0, 0.0]);
        set_vector(&mut h, "Light", "scale", [0.0, 0.0, 0.0]);
        let out = h.ok(
            "scene.validate",
            json!({"targets": [{"subject": "Cube", "light": "Light"}]}),
        );
        assert_eq!(out["targets"][0]["state"], "unknown");
        assert_eq!(out["targets"][0]["reasons"], json!(["light:not_evaluated"]));
    }

    #[test]
    fn cycles_samples_stored_as_a_float_are_not_zero() {
        let mut h = Harness::factory();
        h.engine
            .rna_set_str("scene.render.engine", "CYCLES")
            .expect("engine");
        let scene = h.engine.active_scene().expect("scene");
        h.engine
            .idprop_set(scene, "cycles", json!({"samples": 64.0}))
            .expect("property");
        let out = h.ok("scene.validate", json!({}));
        assert!(issues(&out, "invalid_samples").is_empty());
        assert_eq!(out["ok"], true);
        h.engine
            .idprop_set(scene, "cycles", json!({"samples": 0.0}))
            .expect("property");
        let out = h.ok("scene.validate", json!({}));
        assert_eq!(
            issues(&out, "invalid_samples")[0]["message"],
            "Render samples for engine 'CYCLES' must be positive, got 0"
        );
    }

    #[test]
    fn a_collection_hidden_in_viewports_is_not_evaluated() {
        let mut h = cutters();
        let collection = h.engine.find(Kind::Collection, "Cutters").expect("cutters");
        h.engine
            .set_json(collection, "hide_viewport", json!(true))
            .expect("hide");
        let out = cutter_targets(&mut h);
        assert_eq!(out["targets"][0]["state"], "unknown");
        assert_eq!(
            out["targets"][0]["reasons"],
            json!(["support:not_evaluated"])
        );
        assert_eq!(
            out["targets"][2]["reasons"],
            json!(["subject:not_evaluated"])
        );
        // It still renders: the sheet blocks the light, and both lack a material.
        assert_eq!(out["targets"][1]["unblocked_ratio"], 0.0);
        assert_eq!(issues(&out, "no_material").len(), 3);
    }

    /// An armature object, "Rig", whose armature "Arm" has the one bone "Root".
    fn add_rig(h: &mut Harness) -> Handle {
        let armature = h.engine.create(Kind::Armature, "Arm").expect("armature");
        h.engine
            .create_bone(armature, "Root", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], None)
            .expect("bone");
        h.engine
            .create_object("Rig", Some(armature))
            .expect("object")
    }

    fn driver_messages(h: &mut Harness) -> Vec<String> {
        let out = h.ok("scene.validate", json!({}));
        issues(&out, "invalid_driver")
            .iter()
            .map(|issue| issue["message"].as_str().expect("message").to_string())
            .collect()
    }

    #[test]
    fn a_bone_is_one_the_armature_has() {
        let mut h = Harness::factory();
        let rig = add_rig(&mut h);
        // The rig drives its own bone, and the cube reads that bone's transform.
        let curve = h
            .engine
            .driver_add(rig, "pose.bones[\"Root\"].location", 0)
            .expect("driver")[0];
        h.engine
            .driver_set_expression(curve, "0.5")
            .expect("expression");
        let cube = object(&h, "Cube");
        let curve = h.engine.driver_add(cube, "location", 2).expect("driver")[0];
        let variable = h.engine.driver_variable_add(curve, "rx").expect("variable");
        h.engine
            .driver_set_variable_type(variable, drivers::TRANSFORMS as i32)
            .expect("type");
        h.engine
            .driver_set_target_id(variable, 0, Some(rig))
            .expect("target");
        h.engine
            .driver_set_expression(curve, "rx")
            .expect("expression");
        fn bone<'a>(file: &'a Blend<'static>) -> &'a [u8] {
            let target = driver_target(file, "Cube", 0);
            target.field("pchan_name").expect("bone").bytes()
        }
        patch(&mut h, bone, b"Root\0");

        assert_eq!(driver_messages(&mut h), [""; 0]);
        let listed = h.ok("scene.object_inspect", json!({"name": "Rig"}));
        assert_eq!(listed["drivers"][0]["is_valid"], true);
        let listed = h.ok("scene.object_inspect", json!({"name": "Cube"}));
        let target = &listed["drivers"][0]["variables"][0]["targets"][0];
        assert_eq!(target["bone_target"], "Root");
        assert_eq!(target["is_valid"], true);

        // Without the bone neither driver has anything to act on.
        let armature = h.engine.find(Kind::Armature, "Arm").expect("armature");
        let root = h.engine.find_bone(armature, "Root").expect("bone");
        h.engine.remove_bone(armature, root).expect("remove");
        let messages = driver_messages(&mut h);
        assert_eq!(messages.len(), 2, "{messages:?}");
        assert!(
            messages.iter().any(|m| m
                .contains("Rig.pose.bones[\"Root\"].location[0] is invalid (invalid_data_path)")),
            "{messages:?}"
        );
        assert!(
            messages.iter().any(
                |m| m.contains("variable 'rx' targets Rig bone 'Root', which does not resolve")
            ),
            "{messages:?}"
        );
    }

    #[test]
    fn a_path_the_engine_rejects_is_a_broken_target() {
        for (path, valid) in [
            ("location[2]", true),
            ("[\"lift\"]", true),
            ("['lift']", true),
            ("rotation_mode", true),
            ("location[99]", false),
            ("location[-1]", false),
            ("hide_render[0]", false),
            ("..bad[[", false),
            ("['no_such_prop']", false),
            ("[\"lift\"", false),
            // A variable reads one number, not a whole vector.
            ("location", false),
            ("modifiers['Gone'].levels", false),
            ("constraints[\"Gone\"].influence", false),
        ] {
            let mut h = Harness::factory();
            lift_driver(&mut h, path);
            assert_eq!(driver_messages(&mut h).is_empty(), valid, "{path}");
            let listed = h.ok("scene.object_inspect", json!({"name": "Cube"}));
            let target = &listed["drivers"][0]["variables"][0]["targets"][0];
            assert_eq!(target["is_valid"], valid, "{path}");
        }
    }

    #[test]
    fn a_node_is_one_its_tree_has() {
        let mut h = Harness::factory();
        let material = h.engine.create(Kind::Material, "Paint").expect("material");
        let tree = h.engine.ensure_node_tree(material, "Paint").expect("tree");
        let node = h
            .engine
            .create_node(tree, "ShaderNodeValue", "Mix")
            .expect("node");
        let group = h
            .engine
            .create(Kind::ShaderNodeTree, "Group")
            .expect("group");
        let inner = h
            .engine
            .create_node(group, "ShaderNodeValue", "Level")
            .expect("node");
        let cube = object(&h, "Cube");
        let curve = h.engine.driver_add(cube, "location", 2).expect("driver")[0];
        let through = h.engine.driver_variable_add(curve, "a").expect("variable");
        let direct = h.engine.driver_variable_add(curve, "b").expect("variable");
        h.engine
            .driver_set_target(through, 0, Some(material), "node_tree.nodes[\"Mix\"].name")
            .expect("target");
        h.engine
            .driver_set_target(direct, 0, Some(group), "nodes['Level'].name")
            .expect("target");
        h.engine
            .driver_set_expression(curve, "1")
            .expect("expression");
        assert_eq!(driver_messages(&mut h), [""; 0]);

        // A node that is gone takes the paths through it with it.
        h.engine.remove_node(group, inner).expect("remove");
        let messages = driver_messages(&mut h);
        assert_eq!(messages.len(), 1);
        assert!(
            messages[0]
                .contains("variable 'b' targets Group.nodes['Level'].name, which does not resolve"),
            "{messages:?}"
        );
        h.engine.remove_node(tree, node).expect("remove");
        let messages = driver_messages(&mut h);
        assert!(
            messages[0].contains("variable 'a' targets Paint.node_tree.nodes[\"Mix\"].name"),
            "{messages:?}"
        );
    }

    #[test]
    fn a_light_of_no_known_type_is_not_evaluated() {
        let mut h = Harness::factory();
        fn kind<'a>(file: &'a Blend<'static>) -> &'a [u8] {
            let light = file.ids("LA").next().expect("light");
            light.field("type").expect("type").bytes()
        }
        for stored in [99i16, i16::MAX, i16::MIN] {
            patch(&mut h, kind, &stored.to_le_bytes());
            let out = h.ok(
                "scene.validate",
                json!({"targets": [{"subject": "Cube", "light": "Light"}]}),
            );
            let target = &out["targets"][0];
            assert_eq!(target["state"], "unknown", "{stored}");
            assert_eq!(
                target["reasons"],
                json!(["light:not_evaluated"]),
                "{stored}"
            );
            assert!(target.get("type").is_none(), "{stored}");
        }
    }

    #[test]
    fn bones_are_read_from_the_armature_through_any_path() {
        for (on_rig, path, valid) in [
            (false, "bones[\"Root\"].name", true),
            (false, "bones['Root'].name", true),
            (false, "bones[\"Gone\"].name", false),
            (true, "data.bones[\"Root\"].name", true),
            (true, "data.bones['Gone'].name", false),
            (true, "pose.bones[\"Gone\"].location[0]", false),
            // A bone's own properties need its pose channel, which this rig does not have.
            (true, "pose.bones[\"Root\"][\"grip\"]", false),
        ] {
            let mut h = Harness::factory();
            let rig = add_rig(&mut h);
            let armature = h.engine.find(Kind::Armature, "Arm").expect("armature");
            let cube = object(&h, "Cube");
            let curve = h.engine.driver_add(cube, "location", 2).expect("driver")[0];
            let variable = h.engine.driver_variable_add(curve, "v").expect("variable");
            let id = if on_rig { rig } else { armature };
            h.engine
                .driver_set_target(variable, 0, Some(id), path)
                .expect("target");
            h.engine
                .driver_set_expression(curve, "v")
                .expect("expression");
            assert_eq!(driver_messages(&mut h).is_empty(), valid, "{path}");
        }
    }

    /// What the document says of a path, as a driver shows it: valid and broken hold whatever
    /// the stored flag says, and an undecided path is as valid as its flag.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Verdict {
        Valid,
        Broken,
        Undecided,
    }

    /// Whose property a row's variable reads.
    #[derive(Clone, Copy, Debug)]
    enum Of {
        Cube,
        CubeMesh,
        Camera,
        Pin,
        Rig,
        Arm,
        Paint,
        Bare,
        Scene,
    }

    /// A scene with one of each thing a path can go through: a mesh with custom properties,
    /// a geometry-nodes modifier with an input and a plain modifier, an empty, a rig of two
    /// bones, a material with a node and one without a tree, and a constrained light.
    fn paths_scene() -> Harness {
        // Built once: every row reads its own copy.
        static SCENE: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
        let stream =
            SCENE.get_or_init(|| build_paths_scene().engine.document().as_bytes().to_vec());
        let mut h = Harness::empty();
        h.engine = NativeEngine::from_bytes(stream).expect("engine");
        h
    }

    fn build_paths_scene() -> Harness {
        let mut h = Harness::factory();
        let engine = &mut h.engine;
        let cube = engine.find(Kind::Object, "Cube").expect("cube");
        let light = engine.find(Kind::Object, "Light").expect("light");
        engine.create_object("Pin", None).expect("pin");
        let armature = engine.create(Kind::Armature, "Arm").expect("armature");
        let root = engine
            .create_bone(armature, "Root", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], None)
            .expect("bone");
        engine
            .create_bone(
                armature,
                "Tip",
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 2.0],
                Some(root),
            )
            .expect("bone");
        engine.create_object("Rig", Some(armature)).expect("rig");
        let paint = engine.create(Kind::Material, "Paint").expect("material");
        let tree = engine.ensure_node_tree(paint, "Paint").expect("tree");
        engine
            .create_node(tree, "ShaderNodeValue", "Mix")
            .expect("node");
        engine.create(Kind::Material, "Bare").expect("material");
        engine
            .create_modifier(cube, "NODES", "Geo")
            .expect("modifier");
        engine
            .create_modifier(cube, "DISPLACE", "Push")
            .expect("modifier");
        engine
            .create_constraint(light, "COPY_LOCATION", "Follow")
            .expect("constraint");
        engine
            .idprop_set(cube, "lift", json!(0.5))
            .expect("property");
        engine
            .idprop_set(cube, "arr", json!([1.0, 2.0]))
            .expect("property");
        // A geometry-nodes modifier keeps its inputs as properties of its settings. No
        // property writes one, so the modifier borrows the cube's own group.
        fn inputs<'a>(file: &'a Blend<'static>) -> &'a [u8] {
            let cube = file
                .ids("OB")
                .find(|o| o.id_name() == "Cube")
                .expect("cube");
            let geo = cube.list("modifiers").next().expect("modifier");
            geo.field("settings.properties").expect("inputs").bytes()
        }
        let group = h
            .engine
            .document()
            .ids("OB")
            .find(|o| o.id_name() == "Cube")
            .expect("cube")
            .ptr("id.properties");
        assert_ne!(group, 0);
        patch(&mut h, inputs, &group.to_le_bytes());
        h
    }

    /// Whether the cube's driver reads a valid target at `path` of `of`, with the stored
    /// flag clear and with it set.
    fn target_validity(of: Of, path: &str) -> (bool, bool) {
        let mut h = paths_scene();
        let engine = &mut h.engine;
        let cube = engine.find(Kind::Object, "Cube").expect("cube");
        let id = match of {
            Of::Cube => cube,
            Of::CubeMesh => engine.ptr(cube, "data").expect("data").expect("mesh"),
            Of::Camera => engine.find(Kind::Object, "Camera").expect("camera"),
            Of::Pin => engine.find(Kind::Object, "Pin").expect("pin"),
            Of::Rig => engine.find(Kind::Object, "Rig").expect("rig"),
            Of::Arm => engine.find(Kind::Armature, "Arm").expect("armature"),
            Of::Paint => engine.find(Kind::Material, "Paint").expect("material"),
            Of::Bare => engine.find(Kind::Material, "Bare").expect("material"),
            Of::Scene => engine.active_scene().expect("scene"),
        };
        let curve = engine.driver_add(cube, "location", 2).expect("driver")[0];
        let variable = engine.driver_variable_add(curve, "v").expect("variable");
        engine
            .driver_set_target(variable, 0, Some(id), path)
            .expect("target");
        engine
            .driver_set_expression(curve, "v")
            .expect("expression");
        let valid = |h: &mut Harness| {
            let listed = h.ok("scene.object_inspect", json!({"name": "Cube"}));
            let target = &listed["drivers"][0]["variables"][0]["targets"][0];
            let valid = target["is_valid"].as_bool().expect("validity");
            // scene.validate agrees with what scene.object_inspect lists.
            assert_eq!(driver_messages(h).is_empty(), valid, "{path}");
            valid
        };
        let clear = valid(&mut h);
        fn flag<'a>(file: &'a Blend<'static>) -> &'a [u8] {
            let target = driver_target(file, "Cube", 0);
            target.field("flag").expect("flag").bytes()
        }
        patch(&mut h, flag, &16i16.to_le_bytes());
        (clear, valid(&mut h))
    }

    #[test]
    fn the_document_decides_each_target_path() {
        use Of::*;
        use Verdict::*;
        let rows: &[(Of, &str, Verdict)] = &[
            // The document, or the engine reading it, shows the property.
            (Cube, "location[2]", Valid),
            (Cube, "rotation_mode", Valid),
            (Cube, "[\"lift\"]", Valid),
            (Cube, "['lift']", Valid),
            (Cube, "[\"arr\"][1]", Valid),
            (Cube, "modifiers[\"Push\"].strength", Valid),
            (Cube, "modifiers[1].strength", Valid),
            (Cube, "modifiers[\"Geo\"][\"lift\"]", Valid),
            (Cube, "modifiers[0][\"lift\"]", Valid),
            (Cube, "modifiers['Geo'][\"arr\"][0]", Valid),
            (Camera, "data.lens", Valid),
            (Arm, "bones[\"Root\"].name", Valid),
            (Rig, "data.bones[\"Tip\"].name", Valid),
            (Paint, "node_tree.nodes[\"Mix\"].name", Valid),
            // The document shows there is nothing at the path: an index outside what is
            // there, a name nothing has, a pointer to nothing, or no path at all.
            (Cube, "location[99]", Broken),
            (Cube, "location[-1]", Broken),
            (Cube, "location", Broken),
            (Cube, "hide_render[0]", Broken),
            (Cube, "..bad[[", Broken),
            (Cube, "", Broken),
            (Cube, "[\"lift\"", Broken),
            (Cube, "['nope']", Broken),
            (Cube, "[\"lift\"][3]", Broken),
            (Cube, "[\"arr\"][2]", Broken),
            (Cube, "[\"arr\"]", Broken),
            (Cube, "modifiers[\"Gone\"].strength", Broken),
            (Cube, "modifiers[7].strength", Broken),
            (Cube, "modifiers[\"Geo\"][\"nope\"]", Broken),
            (Cube, "constraints[\"Gone\"].influence", Broken),
            (Cube, "parent.location[0]", Broken),
            (Cube, "material_slots[0].material.diffuse_color[0]", Broken),
            (Cube, "material_slots[0].diffuse_color[0]", Broken),
            (Cube, "data.shape_keys.key_blocks[\"Smile\"].value", Broken),
            (CubeMesh, "shape_keys.key_blocks[\"Smile\"].value", Broken),
            (Pin, "data.lens", Broken),
            (
                Bare,
                "node_tree.nodes[\"Mix\"].inputs[0].default_value",
                Broken,
            ),
            (Paint, "node_tree.nodes[\"Gone\"].name", Broken),
            (Paint, "node_tree.nodes[5].name", Broken),
            (Paint, "node_tree.nodes[\"Mix\"][\"nope\"]", Broken),
            (
                Paint,
                "node_tree.nodes[\"Mix\"].inputs[0].default_value",
                Broken,
            ),
            (Arm, "bones[\"Gone\"].name", Broken),
            (Arm, "bones[\"Root\"][\"nope\"]", Broken),
            (Rig, "data.bones['Gone'].name", Broken),
            (Rig, "pose.bones[\"Gone\"].location[0]", Broken),
            (Rig, "pose.bones[\"Root\"][\"grip\"]", Broken),
            // Neither: a property this engine does not model, or a place whose properties
            // it cannot read. What the file last recorded stands.
            (Cube, "no_such_property", Undecided),
            (Cube, "data.vertices[0].co[0]", Undecided),
            (Cube, "modifiers[\"Push\"].no_such_setting", Undecided),
            (Cube, "modifiers[\"Push\"][\"custom\"]", Undecided),
            (Rig, "pose.bones[\"Root\"].location[0]", Undecided),
            (Scene, "cycles.samples", Valid),
            (Scene, "cycles.no_such_setting", Undecided),
        ];
        let mut wrong = Vec::new();
        for (of, path, verdict) in rows {
            let seen = match target_validity(*of, path) {
                (true, true) => Valid,
                (false, false) => Broken,
                (true, false) => Undecided,
                (false, true) => panic!("{of:?} {path}: valid only when flagged invalid"),
            };
            if seen != *verdict {
                wrong.push(format!("{of:?} {path}: {seen:?}, not {verdict:?}"));
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    #[test]
    fn a_bone_is_found_in_a_tree_that_loops() {
        let mut h = Harness::factory();
        let engine = &mut h.engine;
        let armature = engine.create(Kind::Armature, "Arm").expect("armature");
        let bone = |engine: &mut NativeEngine, name: &str, parent| {
            engine
                .create_bone(armature, name, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], parent)
                .expect("bone")
        };
        let a = bone(engine, "A", None);
        let b = bone(engine, "B", None);
        bone(engine, "Target", Some(a));
        bone(engine, "C", Some(b));
        let rig = engine.create_object("Rig", Some(armature)).expect("rig");
        let cube = engine.find(Kind::Object, "Cube").expect("cube");
        let curve = engine.driver_add(cube, "location", 2).expect("driver")[0];
        let variable = engine.driver_variable_add(curve, "rx").expect("variable");
        engine.driver_set_variable_type(variable, 3).expect("type");
        engine
            .driver_set_target_id(variable, 0, Some(rig))
            .expect("target");
        engine
            .driver_set_expression(curve, "rx")
            .expect("expression");

        // B's children become C then B, and C's children C then B: a loop two bones wide.
        fn bone_named<'a>(file: &'a Blend<'static>, name: &str) -> Record<'a> {
            let armature = file.ids("AR").next().expect("armature");
            armature
                .list("bonebase")
                .flat_map(|root| std::iter::once(root).chain(root.list("childbase")))
                .find(|bone| bone.string("name") == name)
                .expect("bone")
        }
        fn c_next<'a>(file: &'a Blend<'static>) -> &'a [u8] {
            bone_named(file, "C").field("next").expect("next").bytes()
        }
        fn c_children<'a>(file: &'a Blend<'static>) -> &'a [u8] {
            let children = bone_named(file, "C").field("childbase.first");
            children.expect("children").bytes()
        }
        fn wanted<'a>(file: &'a Blend<'static>) -> &'a [u8] {
            let target = driver_target(file, "Cube", 0);
            target.field("pchan_name").expect("bone").bytes()
        }
        let file = h.engine.document();
        let (b, c) = (bone_named(file, "B").old(), bone_named(file, "C").old());
        patch(&mut h, c_next, &b.to_le_bytes());
        patch(&mut h, c_children, &c.to_le_bytes());

        // A bone on the far side of the loop is still found, and one that is nowhere is not.
        patch(&mut h, wanted, b"Target\0");
        assert_eq!(driver_messages(&mut h), [""; 0]);
        patch(&mut h, wanted, b"Absent\0");
        let started = std::time::Instant::now();
        assert_eq!(driver_messages(&mut h).len(), 1);
        assert!(started.elapsed().as_secs() < 5, "{:?}", started.elapsed());
    }

    #[test]
    fn a_scene_from_before_collections_uses_its_bases() {
        let mut h = Harness::factory();
        add_plane(&mut h, "Floor", 10.0, [0.0, 0.0, -1.0]);
        // A file from before collections has neither the scene's collection nor EEVEE's
        // samples, and lists its objects as bases. Renaming the two members in the file's
        // own description of its structures, and handing the scene the view layer's bases,
        // makes this file read like one.
        let file = h.engine.document();
        let scene = file.ids("SC").next().expect("scene");
        let offset = |bytes: &[u8]| bytes.as_ptr() as usize - file.as_bytes().as_ptr() as usize;
        let layer = scene.list("view_layers").next().expect("view layer");
        let from = offset(layer.field("object_bases").expect("bases").bytes());
        let to = offset(scene.field("base").expect("bases").bytes());
        let mut stream = file.as_bytes().to_vec();
        let bases = stream[from..from + 16].to_vec();
        stream[to..to + 16].copy_from_slice(&bases);
        for member in [&b"*master_collection\0"[..], b"taa_render_samples\0"] {
            let at = stream
                .windows(member.len())
                .position(|window| window == member)
                .expect("member");
            stream[at + member.len() - 2] = b'_';
        }
        h.engine = NativeEngine::from_bytes(&stream).expect("engine");
        let scene = h.engine.document().ids("SC").next().expect("scene");
        assert!(scene.field("master_collection").is_none());
        assert!(scene.field("eevee.taa_render_samples").is_none());
        assert_eq!(scene.list("base").count(), 4);

        let out = h.ok(
            "scene.validate",
            json!({"targets": [{"subject": "Cube", "support": "Floor"}]}),
        );
        // No samples setting is not a setting of zero samples.
        assert!(issues(&out, "invalid_samples").is_empty(), "{out:#}");
        assert_eq!(out["ok"], true);
        // Every base is in: the floor supports, and both meshes lack a material.
        assert_eq!(out["targets"][0]["state"], "resting", "{out:#}");
        assert_eq!(issues(&out, "no_material").len(), 2);
    }

    #[test]
    fn bones_are_found_however_their_lists_are_tied() {
        const BONES: usize = 64;
        let mut h = Harness::factory();
        let armature = h.engine.create(Kind::Armature, "Arm").expect("armature");
        for index in 0..BONES {
            let name = format!("B{index}");
            h.engine
                .create_bone(armature, &name, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], None)
                .expect("bone");
        }
        h.engine.create_object("Rig", Some(armature)).expect("rig");
        // Every bone's children become the armature's whole list of bones.
        let file = h.engine.document();
        let armature = file.ids("AR").next().expect("armature");
        let roots: Vec<Record<'_>> = armature.list("bonebase").collect();
        assert_eq!(roots.len(), BONES);
        let mut stream = file.as_bytes().to_vec();
        for bone in &roots {
            let children = bone.field("childbase.first").expect("children").bytes();
            let at = children.as_ptr() as usize - file.as_bytes().as_ptr() as usize;
            stream[at..at + 8].copy_from_slice(&roots[0].old().to_le_bytes());
        }
        h.engine = NativeEngine::from_bytes(&stream).expect("engine");
        let file = h.engine.document();
        let rig = file.ids("OB").find(|object| object.id_name() == "Rig");
        let rig = rig.expect("rig");

        let paths = drivers::Paths::new(&h.engine);
        assert!(paths.object_bone(rig, "B0"));
        assert!(paths.object_bone(rig, "B63"));
        assert!(!paths.object_bone(rig, "Absent"));

        // The command answers.
        let out = h.ok("scene.validate", json!({}));
        assert!(issues(&out, "invalid_driver").is_empty(), "{out:#}");
    }

    #[test]
    fn a_driven_modifier_input_is_a_path_the_document_decides() {
        let mut h = Harness::factory();
        let engine = &mut h.engine;
        let cube = engine.find(Kind::Object, "Cube").expect("cube");
        engine
            .create_modifier(cube, "NODES", "Geo")
            .expect("modifier");
        engine
            .idprop_set(cube, "Socket_2", json!(0.5))
            .expect("property");
        engine
            .idprop_set(cube, "a_name_as_long_as_the_paths", json!(0.5))
            .expect("property");
        let curve = engine
            .driver_add(cube, "[\"a_name_as_long_as_the_paths\"]", 0)
            .expect("driver")[0];
        engine
            .driver_set_expression(curve, "1.0")
            .expect("expression");
        // A geometry-nodes modifier keeps its inputs as properties of its settings. No
        // property writes one, so the modifier borrows the cube's own group.
        fn inputs<'a>(file: &'a Blend<'static>) -> &'a [u8] {
            let cube = file.ids("OB").find(|o| o.id_name() == "Cube");
            let geo = cube.expect("cube").list("modifiers").next();
            let geo = geo.expect("modifier");
            geo.field("settings.properties").expect("inputs").bytes()
        }
        let cube = h
            .engine
            .document()
            .ids("OB")
            .find(|o| o.id_name() == "Cube");
        let group = cube.expect("cube").ptr("id.properties");
        assert_ne!(group, 0);
        patch(&mut h, inputs, &group.to_le_bytes());
        assert_eq!(driver_messages(&mut h), [""; 0]);

        // The driver now drives the input, by the modifier's name and by its position.
        fn driven<'a>(file: &'a Blend<'static>) -> &'a [u8] {
            driver_at(file, "Cube", 0).1.string("rna_path").as_bytes()
        }
        for path in [
            "modifiers[\"Geo\"][\"Socket_2\"]\0",
            "modifiers[0][\"Socket_2\"]\0",
        ] {
            patch(&mut h, driven, path.as_bytes());
            assert_eq!(driver_messages(&mut h), [""; 0], "{path}");
            let listed = h.ok("scene.object_inspect", json!({"name": "Cube"}));
            assert_eq!(listed["drivers"][0]["is_valid"], true, "{path}");
        }
        // An input the modifier does not have is nothing to drive.
        patch(&mut h, driven, b"modifiers[\"Geo\"][\"Socket_9\"]\0");
        assert_eq!(driver_messages(&mut h).len(), 1);
        let listed = h.ok("scene.object_inspect", json!({"name": "Cube"}));
        assert_eq!(listed["drivers"][0]["is_valid"], false);
    }

    #[test]
    fn a_material_set_many_groups_deep_is_found() {
        const TREES: usize = 12;
        let mut h = Harness::factory();
        let engine = &mut h.engine;
        let cube = engine.find(Kind::Object, "Cube").expect("cube");
        engine
            .create_modifier(cube, "NODES", "Geo")
            .expect("modifier");
        for index in 0..TREES {
            let name = format!("G{index:02}");
            let tree = engine.create(Kind::ShaderNodeTree, &name).expect("tree");
            engine
                .create_node(tree, "ShaderNodeValue", "Inner")
                .expect("node");
        }
        // The modifier runs the first tree, and each tree's node is a group of the next. In
        // one document the last node sets a material; in the other it is a group of the
        // first tree again.
        let (set, looped) = {
            let file = h.engine.document();
            let at = |bytes: &[u8]| bytes.as_ptr() as usize - file.as_bytes().as_ptr() as usize;
            let mut trees: Vec<Record<'_>> = file.ids("NT").collect();
            trees.sort_by_key(|tree| tree.id_name());
            assert_eq!(trees.len(), TREES);
            let nodes: Vec<Record<'_>> = trees
                .iter()
                .map(|tree| tree.list("nodes").next().expect("node"))
                .collect();
            let cube = file.ids("OB").find(|object| object.id_name() == "Cube");
            let geo = cube.expect("cube").list("modifiers").next();
            let geo = geo.expect("modifier");
            assert_ne!(geo.int("modifier.mode") & 2, 0);
            let mut stream = file.as_bytes().to_vec();
            let point = |stream: &mut Vec<u8>, from: Record<'_>, member: &str, to: u64| {
                let from = at(from.field(member).expect("pointer").bytes());
                stream[from..from + 8].copy_from_slice(&to.to_le_bytes());
            };
            point(&mut stream, geo, "node_group", trees[0].old());
            for (node, next) in nodes.iter().zip(&trees[1..]) {
                point(&mut stream, *node, "id", next.old());
            }
            let mut looped = stream.clone();
            point(&mut looped, nodes[TREES - 1], "id", trees[0].old());
            let kind = at(nodes[TREES - 1].field("idname").expect("type").bytes());
            let named = b"GeometryNodeSetMaterial\0";
            stream[kind..kind + named.len()].copy_from_slice(named);
            (stream, looped)
        };
        let mut lacking = |stream: &[u8]| {
            h.engine = NativeEngine::from_bytes(stream).expect("engine");
            let out = h.ok("scene.validate", json!({}));
            let lacking = issues(&out, "no_material");
            lacking.iter().any(|issue| issue["object"] == "Cube")
        };
        // The node that sets a material is found however deep its group is, and trees that
        // lead back into each other without one are read to the end.
        assert!(!lacking(&set));
        assert!(lacking(&looped));
    }
}
