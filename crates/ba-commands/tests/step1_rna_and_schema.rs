//! Step 1 of the C ABI RNA surface, wired into scripts: the schema oracle describes every
//! struct a scene needs, multi-output functions return a tuple, linked/driven/animated writes
//! are refused with their own codes, NaN and out-of-range values are refused, and bpy_struct's
//! members beyond properties work (id_data, socket links, drivers, keyframe_delete,
//! id_properties_ui, is_property_set, path_resolve, Mesh.from_pydata, colour components,
//! bpy.ops context overrides). GPU-free, on the shared engine.
#![cfg(feature = "script")]

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, CommandError};
use ba_spec::SpecRegistry;
use blender_sys::{BlenderEngine, shared_engine};
use serde_json::{Value, json};

/// An installed library older than the binding runs scripts without D and C; skip then.
fn rna_available() -> bool {
    let available = blender_sys::rna::available();
    if !available {
        eprintln!("skipped: {}", blender_sys::rna::UNAVAILABLE);
    }
    available
}

struct Session<'a> {
    eng: &'a BlenderEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    cfg: BaConfig,
}

impl<'a> Session<'a> {
    fn new(eng: &'a BlenderEngine, name: &str) -> Self {
        let mut session = Self {
            eng,
            handlers: HandlerRegistry::new(),
            specs: SpecRegistry::load_all(),
            state: SessionState::new(name),
            cfg: BaConfig::default(),
        };
        session.ok("session.reset", json!({}));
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
            .unwrap_or_else(|e| panic!("{cmd} {params} failed: {e:?}"))
    }

    /// The program's result; the run succeeded.
    fn run(&mut self, code: &str) -> Value {
        self.ok("script.run", json!({"code": code}))["result"].take()
    }

    /// The program's result, or the run's error.
    fn try_run(&mut self, code: &str) -> Result<Value, CommandError> {
        self.call("script.run", json!({"code": code}))
            .map(|value| value["result"].clone())
    }

    fn describe(&mut self, id: &str) -> Value {
        self.ok("schema.describe", json!({"id": id}))
    }
}

/// A schema.describe property by name.
fn property<'v>(describe: &'v Value, name: &str) -> &'v Value {
    describe["properties"]
        .as_array()
        .unwrap_or_else(|| panic!("no properties: {describe}"))
        .iter()
        .find(|entry| entry["name"] == json!(name))
        .unwrap_or_else(|| panic!("no property '{name}' in {describe}"))
}

/// A schema.describe function by name.
fn function<'v>(describe: &'v Value, name: &str) -> &'v Value {
    describe["functions"]
        .as_array()
        .unwrap_or_else(|| panic!("no functions: {describe}"))
        .iter()
        .find(|entry| entry["name"] == json!(name))
        .unwrap_or_else(|| panic!("no function '{name}' in {describe}"))
}

/// #1: every struct a scene works through describes without crashing, with properties and their
/// enums intact. #15: a struct's functions are listed, a multi-output one with its outputs.
#[test]
fn schema_describe_structs_and_functions() {
    shared_engine(false, |eng| {
        if !rna_available() {
            return;
        }
        let mut s = Session::new(eng, "teartest-step1-rna-schema");
        for id in [
            "Object",
            "Scene",
            "RenderSettings",
            "Mesh",
            "Light",
            "Camera",
        ] {
            let described = s.describe(id);
            assert_eq!(described["kind"], json!("struct"), "{id}: {described}");
            assert_eq!(described["id"], json!(id), "{id}: {described}");
            let properties = described["properties"]
                .as_array()
                .unwrap_or_else(|| panic!("{id}: no properties: {described}"));
            assert!(!properties.is_empty(), "{id}: no properties: {described}");
            for entry in properties {
                let name = entry["name"].as_str().unwrap_or("");
                assert!(!name.is_empty(), "{id}: unnamed property {entry}");
                assert!(
                    !entry["type"].as_str().unwrap_or("").is_empty(),
                    "{id}: property '{name}' has no type: {entry}"
                );
                if let Some(items) = entry.get("enum") {
                    let items = items
                        .as_array()
                        .unwrap_or_else(|| panic!("{id}.{name}: enum is not an array: {entry}"));
                    for item in items {
                        assert!(
                            item.as_str().is_some_and(|text| !text.is_empty()),
                            "{id}.{name}: bad enum item {item}"
                        );
                    }
                }
            }
        }

        let object = s.describe("Object");
        let location = property(&object, "location");
        assert_eq!(location["type"], json!("FLOAT"), "{location}");
        assert_eq!(location["array_length"], json!(3), "{location}");
        assert_eq!(location["readonly"], json!(false), "{location}");
        let rotation_mode = property(&object, "rotation_mode");
        assert_eq!(rotation_mode["type"], json!("ENUM"), "{rotation_mode}");
        assert!(
            rotation_mode["enum"]
                .as_array()
                .is_some_and(|items| items.iter().any(|item| item == "QUATERNION")),
            "rotation_mode enum: {rotation_mode}"
        );

        let render = s.describe("RenderSettings");
        let resolution = property(&render, "resolution_x");
        assert_eq!(resolution["type"], json!("INT"), "{resolution}");
        assert_eq!(resolution["readonly"], json!(false), "{resolution}");

        let scene = s.describe("Scene");
        assert_eq!(property(&scene, "render")["type"], json!("POINTER"));
        assert_eq!(
            property(&s.describe("Mesh"), "vertices")["type"],
            json!("COLLECTION")
        );
        // Light is the base struct every light type has: type, colour and exposure live
        // there, while energy belongs to the types that carry power.
        let light = s.describe("Light");
        assert_eq!(property(&light, "type")["type"], json!("ENUM"), "{light}");
        assert_eq!(property(&light, "color")["type"], json!("FLOAT"), "{light}");
        assert_eq!(
            property(&light, "color")["array_length"],
            json!(3),
            "{light}"
        );
        assert_eq!(
            property(&light, "exposure")["type"],
            json!("FLOAT"),
            "{light}"
        );
        assert!(
            !light["properties"]
                .as_array()
                .unwrap()
                .iter()
                .any(|entry| entry["name"] == json!("energy")),
            "energy is not on the base Light struct: {light}"
        );
        let point_light = s.describe("PointLight");
        assert_eq!(
            property(&point_light, "energy")["type"],
            json!("FLOAT"),
            "{point_light}"
        );
        assert_eq!(
            property(&point_light, "energy")["readonly"],
            json!(false),
            "{point_light}"
        );
        assert_eq!(
            property(&s.describe("Camera"), "lens")["type"],
            json!("FLOAT")
        );

        // #15: functions are listed, and a multi-output function says which parameters are
        // outputs (bpy's function metadata).
        let functions = object["functions"]
            .as_array()
            .unwrap_or_else(|| panic!("Object: no functions: {object}"));
        assert!(!functions.is_empty(), "Object: no functions: {object}");
        let ray_cast = function(&object, "ray_cast");
        let ray_parameters = ray_cast["parameters"]
            .as_array()
            .unwrap_or_else(|| panic!("ray_cast: no parameters: {ray_cast}"));
        let origin = ray_parameters
            .iter()
            .find(|parameter| parameter["name"] == json!("origin"))
            .unwrap_or_else(|| panic!("ray_cast: no origin: {ray_cast}"));
        assert_eq!(origin["output"], json!(false), "{ray_cast}");
        let outputs: Vec<&str> = ray_parameters
            .iter()
            .filter(|parameter| parameter["output"] == json!(true))
            .filter_map(|parameter| parameter["name"].as_str())
            .collect();
        assert_eq!(
            outputs,
            ["result", "location", "normal", "index"],
            "ray_cast outputs: {ray_cast}"
        );

        // The scene's ray_cast has six, the object it hits among them.
        let scene_ray = function(&scene, "ray_cast");
        let scene_outputs: Vec<&Value> = scene_ray["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|parameter| parameter["output"] == json!(true))
            .collect();
        assert_eq!(scene_outputs.len(), 6, "scene.ray_cast: {scene_ray}");
        let hit_object = scene_outputs
            .iter()
            .find(|parameter| parameter["name"] == json!("object"))
            .unwrap_or_else(|| panic!("scene.ray_cast has no object output: {scene_ray}"));
        assert_eq!(hit_object["type"], json!("POINTER"), "{scene_ray}");

        // A node type describes its sockets and properties.
        let node = s.describe("ShaderNodeBsdfPrincipled");
        assert_eq!(node["kind"], json!("shader_node"), "{node}");
        let inputs = node["inputs"]
            .as_array()
            .unwrap_or_else(|| panic!("node: no inputs: {node}"));
        assert!(inputs.len() > 5, "node: too few inputs: {node}");
        assert!(
            inputs
                .iter()
                .any(|input| input["name"] == json!("Base Color")),
            "node: no Base Color socket: {node}"
        );
        for input in inputs {
            assert!(
                input["name"].as_str().is_some_and(|name| !name.is_empty()),
                "node: unnamed socket {input}"
            );
            assert!(
                input["type"].as_str().is_some_and(|t| !t.is_empty()),
                "node: socket without type {input}"
            );
        }
        for entry in node["properties"].as_array().into_iter().flatten() {
            assert!(
                entry["name"].as_str().is_some_and(|name| !name.is_empty()),
                "node: unnamed property {entry}"
            );
        }
    });
}

/// #4: a function with several outputs returns them in declaration order, a pointer output as
/// the struct it names.
#[test]
fn multi_output_functions_return_a_tuple() {
    shared_engine(false, |eng| {
        if !rna_available() {
            return;
        }
        let mut s = Session::new(eng, "teartest-step1-rna-tuple");
        let out = s.run(
            r#"
            await bpy.ops.mesh.primitive_cube_add({size: 2});
            const cube = D.objects["Cube"];
            const round = (list) => list.map((n) => Math.round(n * 1000) / 1000);
            const hit = cube.ray_cast([0, 0, 5], [0, 0, -1]);
            const near = cube.closest_point_on_mesh([0, 0, 3]);
            const scene = C.scene.ray_cast(C.evaluated_depsgraph_get(), [0, 0, 5], [0, 0, -1]);
            return {
              hit: [hit.length, hit[0], round(hit[1]), round(hit[2]), hit[3] >= 0],
              near: [near.length, near[0], round(near[1]), round(near[2]), near[3] >= 0],
              scene: [scene.length, scene[0], scene[4] === null ? null : scene[4].name, scene[5].length, scene[5].toArray()[3].length],
            };
            "#,
        );
        assert_eq!(
            out["hit"],
            json!([4, true, [0, 0, 1], [0, 0, 1], true]),
            "{out}"
        );
        assert_eq!(
            out["near"],
            json!([4, true, [0, 0, 1], [0, 0, 1], true]),
            "{out}"
        );
        assert_eq!(
            out["scene"],
            json!([6, true, "Cube", 4, 4]),
            "scene.ray_cast: {out}"
        );
    });
}

/// #2: a linked input socket's default_value cannot be written (its link owns it), and a
/// property a driver owns cannot be written until the driver is muted.
#[test]
fn linked_sockets_and_drivers_refuse_writes() {
    shared_engine(false, |eng| {
        if !rna_available() {
            return;
        }
        let mut s = Session::new(eng, "teartest-step1-rna-driven");
        let out = s.run(
            r#"
            const code = (f) => { try { f(); return "no error"; } catch (e) { return e.code; } };
            const tree = D.node_groups.new("link_tree", "ShaderNodeTree");
            const rgb = tree.nodes.new("ShaderNodeRGB");
            const bsdf = tree.nodes.new("ShaderNodeBsdfPrincipled");
            const base = bsdf.inputs.get(0);
            tree.links.new(rgb.outputs.get(0), base);
            const linked = {
              array: code(() => { base.default_value = [1, 0, 0, 1]; }),
              index: code(() => { base.default_value[0] = 1; }),
              component: code(() => { base.default_value.r = 1; }),
              links: base.links.length,
              from: base.links[0].from_node.name,
              from_socket: base.links[0].from_socket.name,
              to_socket: base.links[0].to_socket.name,
              outputs: rgb.outputs.get(0).links.length,
            };
            const other = tree.nodes.new("ShaderNodeBsdfPrincipled");
            const free = other.inputs.get(0);
            free.default_value = [0.1, 0.2, 0.3, 1];
            free.default_value[2] = 0.75;
            free.default_value.a = 0.5;
            const unlinked = {
              values: free.default_value.toArray().map((n) => Math.round(n * 1000) / 1000),
              read: [free.default_value[0], free.default_value.b, free.default_value.a],
            };

            // Each F-Curve is looked up from its owner again for each use: a driver_add handle
            // lives until the next RNA call.
            const ob = D.objects.new("drv_ob", null); C.scene.collection.objects.link(ob);
            ob.driver_add("location", 0);
            const location = () => ob.animation_data.drivers.get(0);
            location().driver.expression = "2.0";
            const driven_location = code(() => { ob.location.x = 5; });
            location().mute = true;
            ob.location.x = 5;
            const muted_location = ob.location.x;

            const light = D.lights.new("drv_light", "POINT");
            light.driver_add("energy", 0);
            const energy = () => light.animation_data.drivers.get(0);
            energy().driver.expression = "3.0";
            const driven_energy = code(() => { light.energy = 8; });
            energy().mute = true;
            light.energy = 8;
            const muted_energy = light.energy;

            ob["foo"] = 1.0;
            ob.driver_add('["foo"]', 0);
            const custom = () => ob.animation_data.drivers.filter((d) => d.data_path === '["foo"]')[0];
            custom().driver.expression = "1.0";
            const driven_custom = code(() => { ob["foo"] = 4; });
            custom().mute = true;
            ob["foo"] = 4;
            const muted_custom = ob["foo"];

            const driven_node = tree.nodes.new("ShaderNodeBsdfPrincipled");
            const socket = driven_node.inputs.get(0);
            const path = 'nodes["' + driven_node.name + '"].inputs[0].default_value';
            tree.driver_add(path, 0);
            const socket_driver = () => tree.animation_data.drivers.get(0);
            socket_driver().driver.expression = "1.0";
            const driven_socket = code(() => { socket.default_value[0] = 0.5; });
            socket_driver().mute = true;
            socket.default_value[0] = 0.5;
            const muted_socket = socket.default_value[0];

            return {rgb: rgb.name, linked, unlinked, driven_location, muted_location,
                    driven_energy, muted_energy, driven_custom, muted_custom, driven_socket,
                    muted_socket};
            "#,
        );
        assert_eq!(out["linked"]["array"], json!("RNA_LINKED"), "{out}");
        assert_eq!(out["linked"]["index"], json!("RNA_LINKED"), "{out}");
        assert_eq!(out["linked"]["component"], json!("RNA_LINKED"), "{out}");
        assert_eq!(out["linked"]["links"], json!(1), "socket.links: {out}");
        assert_eq!(
            out["linked"]["from"], out["rgb"],
            "socket.links from_node: {out}"
        );
        assert_eq!(out["linked"]["from_socket"], json!("Color"), "{out}");
        assert_eq!(out["linked"]["to_socket"], json!("Base Color"), "{out}");
        assert_eq!(
            out["linked"]["outputs"],
            json!(1),
            "an output's links: {out}"
        );
        assert_eq!(
            out["unlinked"]["values"],
            json!([0.1, 0.2, 0.75, 0.5]),
            "{out}"
        );
        let read = out["unlinked"]["read"].as_array().expect("read array");
        assert_eq!(read.len(), 3, "{out}");
        assert!((read[0].as_f64().unwrap() - 0.1).abs() < 1e-6, "{out}");
        assert!((read[1].as_f64().unwrap() - 0.75).abs() < 1e-6, "{out}");
        assert!((read[2].as_f64().unwrap() - 0.5).abs() < 1e-6, "{out}");
        assert_eq!(out["driven_location"], json!("RNA_DRIVEN"), "{out}");
        assert_eq!(out["muted_location"].as_f64(), Some(5.0), "{out}");
        assert_eq!(out["driven_energy"], json!("RNA_DRIVEN"), "{out}");
        assert_eq!(out["muted_energy"].as_f64(), Some(8.0), "{out}");
        assert_eq!(out["driven_custom"], json!("RNA_DRIVEN"), "{out}");
        assert_eq!(out["muted_custom"].as_f64(), Some(4.0), "{out}");
        assert_eq!(out["driven_socket"], json!("RNA_DRIVEN"), "{out}");
        assert_eq!(out["muted_socket"].as_f64(), Some(0.5), "{out}");
    });
}

/// #2: a property an F-curve still animates must be keyframed after writing it. A save refuses
/// (the file is not written, the script sees RNA_ANIMATED); a run that leaves it overwritten
/// fails and an atomic run rolls back; keyframing the write succeeds.
#[test]
fn animated_writes_need_keyframes() {
    shared_engine(false, |eng| {
        if !rna_available() {
            return;
        }
        let mut s = Session::new(eng, "teartest-step1-rna-anim");
        s.run(
            r#"
            const me = D.meshes.new("RollMe");
            me.from_pydata([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                            [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], [],
                           [[0, 1, 2, 3], [4, 7, 6, 5], [0, 4, 5, 1], [1, 5, 6, 2],
                            [2, 6, 7, 3], [3, 7, 4, 0]]);
            C.scene.collection.objects.link(D.objects.new("Roll", me));
            return "made";
            "#,
        );

        // The keyframe first, so a curve animates location from here on.
        let out = s.run(
            r#"
            const ob = D.objects["Roll"];
            ob.location.x = 7;
            ob.keyframe_insert("location", 0, 1);
            return ob.location.x;
            "#,
        );
        assert_eq!(out.as_f64(), Some(7.0), "{out}");

        // session.save refuses: nothing reaches the disk and the script sees RNA_ANIMATED.
        let path =
            std::env::temp_dir().join(format!("ba_step1_animated_{}.blend", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let out = s.run(&format!(
            r#"
            const ob = D.objects["Roll"];
            ob.keyframe_insert("location", 0, 1);
            ob.location.x = 5;
            let code = "no error";
            try {{ await ba.session.save({{path: "{path}"}}); }} catch (e) {{ code = e.code; }}
            ob.keyframe_insert("location", 0, 1);
            return code;
            "#,
            path = path.to_string_lossy()
        ));
        assert_eq!(out, json!("RNA_ANIMATED"), "session.save: {out}");
        assert!(
            !path.exists(),
            "session.save wrote {} despite an animated write",
            path.display()
        );
        let _ = std::fs::remove_file(&path);

        // Ending the script with the property overwritten fails the run, names the property and
        // rolls the scene back to before the run.
        let before = s.ok("scene.object_inspect", json!({"name": "Roll"}));
        let err = s
            .try_run(
                r#"
                const ob = D.objects["Roll"];
                ob.scale = [3, 3, 3];
                ob.keyframe_insert("location", 0, 1);
                ob.location.x = 9;
                return "finished";
                "#,
            )
            .expect_err("the run must fail");
        assert_eq!(err.code.as_str(), "SCRIPT_ERROR", "{err:?}");
        assert!(err.message.contains("animated"), "{err:?}");
        let details = err.details.as_ref().expect("details");
        assert_eq!(details["code"], json!("RNA_ANIMATED"), "{err:?}");
        assert_eq!(
            details["properties"][0]["data_path"],
            json!("location"),
            "{err:?}"
        );
        assert_eq!(details["properties"][0]["index"], json!(0), "{err:?}");
        assert_eq!(details["rolled_back"], json!(true), "{err:?}");
        let after = s.ok("scene.object_inspect", json!({"name": "Roll"}));
        assert_eq!(
            after["transform"], before["transform"],
            "the run was rolled back: {after} vs {before}"
        );

        // Keyframing the write answers it: the same edits are kept.
        let out = s.run(
            r#"
            const ob = D.objects["Roll"];
            ob.location.x = 3;
            ob.keyframe_insert("location", 0, 1);
            return ob.location.x;
            "#,
        );
        assert_eq!(out.as_f64(), Some(3.0), "{out}");
    });
}

/// #10: NaN and Infinity never reach a property, an array, a custom property or foreach_set, and
/// a value outside a hard range is refused with RNA_RANGE.
#[test]
fn non_finite_and_out_of_range_values_are_refused() {
    shared_engine(false, |eng| {
        if !rna_available() {
            return;
        }
        let mut s = Session::new(eng, "teartest-step1-rna-values");
        let out = s.run(
            r#"
            const code = (f) => { try { f(); return "no error"; } catch (e) { return e.code; } };
            const mesh = D.meshes.new("values_me");
            const ob = D.objects.new("values", mesh);
            C.scene.collection.objects.link(ob);
            mesh.vertices.add(3);
            return {
              property: code(() => { ob.pass_index = NaN; }),
              array: code(() => { ob.location = [NaN, 0, 0]; }),
              index: code(() => { ob.location.x = Infinity; }),
              custom: code(() => { ob["bad"] = -Infinity; }),
              foreach_set: code(() => { mesh.vertices.foreach_set("co", new Float32Array([0, 0, NaN, 0, 0, 0, 0, 0, 0])); }),
              resolution: code(() => { C.scene.render.resolution_x = -5; }),
              samples: code(() => { C.scene.cycles.samples = -10; }),
            };
            "#,
        );
        for key in ["property", "array", "index", "custom", "foreach_set"] {
            assert_eq!(out[key], json!("RNA_VALUE"), "{key}: {out}");
        }
        assert_eq!(out["resolution"], json!("RNA_RANGE"), "{out}");
        assert_eq!(out["samples"], json!("RNA_RANGE"), "{out}");
        // The refused writes left the values alone.
        let inspected = s.ok("scene.object_inspect", json!({"name": "values"}));
        let location: Vec<f64> = inspected["transform"]["location"]
            .as_array()
            .expect("location")
            .iter()
            .filter_map(Value::as_f64)
            .collect();
        assert_eq!(location, [0.0, 0.0, 0.0], "{inspected}");
    });
}

/// #13: id_data, driver_add/driver_remove, keyframe_delete, id_properties_ui, is_property_set,
/// path_resolve, a light's colour components and a mesh's from_pydata.
#[test]
fn bpy_struct_members_beyond_properties() {
    shared_engine(false, |eng| {
        if !rna_available() {
            return;
        }
        let mut s = Session::new(eng, "teartest-step1-rna-members");
        let out = s.run(
            r#"
            const code = (f) => { try { f(); return "no error"; } catch (e) { return e.code; } };
            const mesh = D.meshes.new("members_me");
            const ob = D.objects.new("members", mesh);
            C.scene.collection.objects.link(ob);

            // A struct handle is good until the next RNA call: read one returned by
            // driver_add before another call replaces its epoch.
            const single = ob.driver_add("location", 0);
            const single_path = single.data_path;
            const single_index = single.array_index;
            const multi = ob.driver_add("rotation_euler", -1);
            const drivers = [single_path, single_index, Array.isArray(multi), multi.length, multi[2].array_index];
            const removed = [ob.driver_remove("location", 0), ob.driver_remove("location", 0), ob.driver_remove("rotation_euler", 2)];

            ob.location = [1, 2, 3];
            ob.keyframe_insert("location", 0, 1);
            ob.keyframe_insert("location", 0, 10);
            // Found again from its owner for each use, as bpy's path would.
            const fcurve = () => ob.animation_data.action.layers.get(0).strips.get(0).channelbags.get(0).fcurves.get(0);
            const keys_before = fcurve().keyframe_points.length;
            const deleted = [ob.keyframe_delete("location", {index: 0, frame: 1}), fcurve().keyframe_points.length, ob.keyframe_delete("location", {index: 0, frame: 1})];

            const ui = D.objects.new("ui_members", null);
            C.scene.collection.objects.link(ui);
            ui["gain"] = 2.5;
            ui.id_properties_ui("gain").update({min: 0, max: 10, soft_min: 1, soft_max: 5, precision: 3, description: "Gain"});
            const dict = ui.id_properties_ui("gain").as_dict();
            const unknown = code(() => ui.id_properties_ui("missing").as_dict());
            ui.id_properties_ui("gain").clear();
            const cleared = ui.id_properties_ui("gain").as_dict();

            const mod = ob.modifiers.new("Bev", "BEVEL");
            const ids = [mod.id_data.name, ob.data.id_data.name];

            const light = D.lights.new("member_light", "POINT");
            light.color = [1, 1, 1];
            light.color.r = 0.5; light.color.g = 0.25; light.color.b = 0.125;
            const color = [light.color[0], light.color.g, light.color.b];

            const set_before = [ui.is_property_set("location"), ui.is_property_set("gain"), ui.is_property_set("nope")];
            ui["cp"] = 1;
            const set_after = [ui.is_property_set("cp"), ui.is_property_set("gain")];

            const data = ob.path_resolve("data");
            const loc = ob.path_resolve("location");
            const self = ob.path_resolve("location", false);
            const paths = [data === null ? null : data.name, loc.length, Math.round(loc[2]), self === null ? null : self.name];

            const py = D.meshes.new("py_me");
            py.from_pydata([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], [], [[0, 1, 2, 3]]);
            const co = new Float32Array(py.vertices.length * 3);
            py.vertices.foreach_get("co", co);
            const from_pydata = {
              counts: [py.vertices.length, py.edges.length, py.polygons.length, py.loops.length],
              co: Array.from(co).map((n) => Math.round(n * 1000) / 1000),
              vertices: py.polygons.get(0).vertices,
              flat: py.polygons.get(0).use_smooth,
            };
            const edged = D.meshes.new("py_edges");
            edged.from_pydata([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1], [1, 2]], []);
            const edged_counts = [edged.vertices.length, edged.edges.length, edged.polygons.length];
            const smooth = D.meshes.new("py_smooth");
            smooth.from_pydata([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [], [[0, 1, 2]], false);
            const smooth_face = [smooth.vertices.length, smooth.polygons.length, smooth.polygons.get(0).use_smooth];
            const empty = D.meshes.new("py_empty");
            empty.from_pydata([], [], []);
            const empty_counts = [empty.vertices.length, empty.polygons.length];

            return {drivers, removed, keys_before, deleted, dict, unknown, cleared, ids, color,
                    set_before, set_after, paths, from_pydata, edged_counts, smooth_face, empty_counts};
            "#,
        );
        assert_eq!(out["drivers"], json!(["location", 0, true, 3, 2]), "{out}");
        assert_eq!(out["removed"], json!([true, false, true]), "{out}");
        assert_eq!(out["keys_before"], json!(2), "{out}");
        assert_eq!(out["deleted"], json!([true, 1, false]), "{out}");
        assert_eq!(out["dict"]["subtype"], json!("NONE"), "{out}");
        assert_eq!(out["dict"]["description"], json!("Gain"), "{out}");
        assert_eq!(out["dict"]["min"].as_f64(), Some(0.0), "{out}");
        assert_eq!(out["dict"]["max"].as_f64(), Some(10.0), "{out}");
        assert_eq!(out["dict"]["soft_min"].as_f64(), Some(1.0), "{out}");
        assert_eq!(out["dict"]["soft_max"].as_f64(), Some(5.0), "{out}");
        assert_eq!(out["dict"]["precision"].as_f64(), Some(3.0), "{out}");
        assert_eq!(out["unknown"], json!("RNA_TYPE"), "{out}");
        assert_eq!(out["cleared"]["subtype"], json!("NONE"), "{out}");
        assert!(
            out["cleared"].get("description").is_none(),
            "clear() dropped the description: {out}"
        );
        assert_eq!(out["ids"], json!(["members", "members_me"]), "{out}");
        assert_eq!(out["color"], json!([0.5, 0.25, 0.125]), "{out}");
        assert_eq!(out["set_before"], json!([true, true, false]), "{out}");
        assert_eq!(out["set_after"], json!([true, true]), "{out}");
        assert_eq!(
            out["paths"],
            json!(["members_me", 3, 3, "members"]),
            "{out}"
        );
        assert_eq!(out["from_pydata"]["counts"], json!([4, 4, 1, 4]), "{out}");
        assert_eq!(out["edged_counts"], json!([3, 2, 0]), "{out}");
        assert_eq!(
            out["from_pydata"]["co"],
            json!([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]),
            "{out}"
        );
        assert_eq!(out["from_pydata"]["vertices"], json!([0, 1, 2, 3]), "{out}");
        assert_eq!(out["from_pydata"]["flat"], json!(false), "{out}");
        assert_eq!(out["smooth_face"], json!([3, 1, true]), "{out}");
        assert_eq!(out["empty_counts"], json!([0, 0]), "{out}");
    });
}

/// bpy.ops context overrides: a handle object serializes as its name under both bpy's names for
/// it, and an unsupported key is refused rather than silently ignored.
#[test]
fn bpy_ops_context_overrides_take_object_names() {
    shared_engine(false, |eng| {
        if !rna_available() {
            return;
        }
        let mut s = Session::new(eng, "teartest-step1-rna-ops");
        let out = s.run(
            r#"
            // Modifiers need mesh data: an Empty accepts neither BEVEL nor SUBSURF.
            const a = D.objects.new("ov_a", D.meshes.new("ov_a_me"));
            const b = D.objects.new("ov_b", D.meshes.new("ov_b_me"));
            C.scene.collection.objects.link(a);
            C.scene.collection.objects.link(b);
            // The view layer's own active object and selection come back after a call that
            // overrides them.
            C.view_layer.objects.active = b;
            a.select_set(false);
            b.select_set(true);
            const state = () => ({active: C.view_layer.objects.active.name,
                                  selected: D.objects.filter((o) => o.select_get()).map((o) => o.name)});
            const before = state();
            await bpy.ops.object.modifier_add({type: "BEVEL"}, {object: a});
            const after = state();
            await bpy.ops.object.modifier_add({type: "SUBSURF"}, {active_object: b});
            const fail = async (f) => { try { await f(); return ["no error", ""]; } catch (e) { return [e.code, e.message]; } };
            const bogus = await fail(() => bpy.ops.object.modifier_add({type: "BEVEL"}, {bogus: 1}));
            const mode = await fail(() => bpy.ops.object.modifier_add({type: "BEVEL"}, {mode: "EDIT"}));
            return {a: a.modifiers.length, b: b.modifiers.length, before, after, bogus, mode};
            "#,
        );
        assert_eq!(out["a"], json!(1), "object override: {out}");
        assert_eq!(out["b"], json!(1), "active_object override: {out}");
        assert_eq!(
            out["before"], out["after"],
            "the override leaves the view layer's active object and selection as they were: {out}"
        );
        // The override's schema names its three keys; anything else is refused before the
        // operator runs (context_override.mode was dropped, not silently ignored).
        assert_eq!(out["bogus"][0], json!("VALIDATION_ERROR"), "{out}");
        assert!(
            out["bogus"][1]
                .as_str()
                .is_some_and(|message| message.contains("context_override.bogus")),
            "unknown override key: {out}"
        );
        assert_eq!(out["mode"][0], json!("VALIDATION_ERROR"), "{out}");
        assert!(
            out["mode"][1]
                .as_str()
                .is_some_and(|message| message.contains("context_override.mode")),
            "unimplemented mode override: {out}"
        );
    });
}

/// #28: a new slotted action's keyframes moved with foreach_set and fc.update() animate in the
/// same script without update_tag(); and (standing ruling) an ID-property write updates a driven
/// property without one too.
#[test]
fn edits_evaluate_in_the_same_script_without_update_tag() {
    shared_engine(false, |eng| {
        if !rna_available() {
            return;
        }
        let mut s = Session::new(eng, "teartest-step1-rna-eval");
        let out = s.run(
            r#"
            const ob = D.objects.new("fc_eval", null);
            C.scene.collection.objects.link(ob);
            ob.location = [0, 0, 0];
            ob.keyframe_insert("location", 0, 1);
            ob.keyframe_insert("location", 0, 24);
            const fcurve = () => ob.animation_data.action.layers.get(0).strips.get(0).channelbags.get(0).fcurves.get(0);
            const points = fcurve().keyframe_points.length;
            fcurve().keyframe_points.foreach_set("co", new Float32Array([1, 2, 24, 9]));
            fcurve().update();
            const rows = await ba.scene.object_inspect({objects: ["fc_eval"], frames: [1, 24]});
            const animated = rows.frames.map((frame) => frame.objects[0].location[0]);

            const ctrl = D.objects.new("ctrl", null);
            const driven = D.objects.new("driven", null);
            C.scene.collection.objects.link(ctrl);
            C.scene.collection.objects.link(driven);
            ctrl["x"] = 1;
            driven.driver_add("location", 0);
            const driver = () => driven.animation_data.drivers.get(0);
            driver().driver.type = "SCRIPTED";
            driver().driver.expression = "x";
            const variable = driver().driver.variables.new();
            variable.name = "x";
            variable.type = "SINGLE_PROP";
            const target = variable.targets[0];
            target.id = ctrl;
            target.data_path = '["x"]';
            const first = (await ba.scene.object_inspect({objects: ["driven"], frames: [1]})).frames[0].objects[0].location[0];
            ctrl["x"] = 2.5;
            const second = (await ba.scene.object_inspect({objects: ["driven"], frames: [1]})).frames[0].objects[0].location[0];
            return {points, animated, first, second};
            "#,
        );
        assert_eq!(out["points"], json!(2), "{out}");
        assert_eq!(
            out["animated"],
            json!([2, 9]),
            "fcurve update in-script: {out}"
        );
        assert_eq!(out["first"].as_f64(), Some(1.0), "{out}");
        assert_eq!(
            out["second"].as_f64(),
            Some(2.5),
            "ID property write drives without update_tag(): {out}"
        );
    });
}

/// The Gallium review's fixes, each one a crash or a wrong answer before it: an ID-property UI
/// default of the wrong type is an error, a socket's links stay usable when one is removed, an
/// ID handle survives an epoch bump, path_resolve carries read-only through, a bracket data path
/// has no spurious dot, a muted link leaves its socket's default_value writable, and an F-curve
/// with no keys does not claim to animate its property.
#[test]
fn the_gallium_review_fixes_stay_fixed() {
    shared_engine(false, |eng| {
        if !rna_available() {
            return;
        }
        let mut s = Session::new(eng, "teartest-step1-rna-gallium");

        // A string property's UI default is a string: a number is refused, and the session
        // answers afterwards (it used to crash on the cast).
        let out = s.run(
            r#"
            const code = (f) => { try { f(); return "no error"; } catch (e) { return e.code; } };
            const ui = D.objects.new("gal_ui", null);
            C.scene.collection.objects.link(ui);
            ui["str_prop"] = "text";
            const refused = code(() => ui.id_properties_ui("str_prop").update({default: 42}));
            const accepted = code(() => ui.id_properties_ui("str_prop").update({default: "other"}));
            return {refused, accepted, value: ui["str_prop"]};
            "#,
        );
        assert_eq!(out["refused"], json!("RNA_TYPE"), "{out}");
        assert_eq!(out["accepted"], json!("no error"), "{out}");
        assert_eq!(
            out["value"],
            json!("text"),
            "a refused default leaves the property: {out}"
        );

        // A socket with two links: the array read before one was removed still names the
        // remaining link, and the socket reports one.
        let out = s.run(
            r#"
            const tree = D.node_groups.new("gal_links", "GeometryNodeTree");
            const cube = tree.nodes.new("GeometryNodeMeshCube");
            const sphere = tree.nodes.new("GeometryNodeMeshUVSphere");
            const socket = tree.nodes.new("GeometryNodeJoinGeometry").inputs.get(0);
            tree.links.new(cube.outputs.get(0), socket);
            tree.links.new(sphere.outputs.get(0), socket);
            const links = socket.links;
            tree.links.remove(links[0]);
            return {read: links.length, left: socket.links.length,
                    survivor: links[1].from_node.name, socket_link: socket.links[0].from_node.name};
            "#,
        );
        assert_eq!(
            out["read"],
            json!(2),
            "the array read before the removal: {out}"
        );
        assert_eq!(out["left"], json!(1), "{out}");
        assert_eq!(out["survivor"], json!("Cube"), "{out}");
        assert_eq!(out["socket_link"], json!("Cube"), "{out}");

        // An embedded node tree's ID handle survives an epoch bump.
        let out = s.run(
            r#"
            const material = D.materials.new("gal_mat");
            material.use_nodes = true;
            const tree = material.node_tree;
            const id = tree.id_data;
            const bump = C.scene.name;
            return {id: id.name, tree: tree.name};
            "#,
        );
        assert_eq!(
            out["id"], out["tree"],
            "id_data still resolves after another call: {out}"
        );

        // path_resolve: the struct it ends at stays editable, a preference stays read-only; a
        // bracket data path is the custom property, with no dot before the bracket.
        let out = s.run(
            r#"
            const code = (f) => { try { f(); return "no error"; } catch (e) { return e.code; } };
            const ob = D.objects.new("gal_ob", D.meshes.new("gal_me"));
            C.scene.collection.objects.link(ob);
            ob.modifiers.new("Bev", "BEVEL");
            const modifier = ob.path_resolve('modifiers["Bev"]', false);
            const bump = C.scene.name;
            modifier.name = "Bev2";
            const view = C.preferences.path_resolve("view", false);
            const prefs_write = code(() => { view.ui_scale = 2.0; });

            const arm = D.armatures.new("gal_arm");
            const rig = D.objects.new("gal_rig", arm);
            C.scene.collection.objects.link(rig);
            C.view_layer.objects.active = rig;
            rig.select_set(true);
            await bpy.ops.object.mode_set({mode: "EDIT"}, {object: rig});
            const galBone = arm.edit_bones.new("Bone");
            galBone.head = [0, 0, 0];
            galBone.tail = [0, 0, 1];
            await bpy.ops.object.mode_set({mode: "OBJECT"}, {object: rig});
            const bone = rig.pose.bones.get("Bone");
            bone["ctrl"] = 0.5;
            bone.keyframe_insert('["ctrl"]', -1, 1);
            const fcurves = rig.animation_data.action.layers.get(0).strips.get(0).channelbags.get(0).fcurves;
            return {modifier: ob.modifiers[0].name, prefs_write,
                    paths: fcurves.map((fcurve) => fcurve.data_path)};
            "#,
        );
        assert_eq!(out["modifier"], json!("Bev2"), "{out}");
        assert_eq!(out["prefs_write"], json!("RNA_READ_ONLY"), "{out}");
        assert_eq!(
            out["paths"],
            json!(["pose.bones[\"Bone\"][\"ctrl\"]"]),
            "a bracket data path has no dot: {out}"
        );

        // A muted link no longer feeds its socket: the default value is what evaluates, so
        // writing it is allowed.
        let out = s.run(
            r#"
            const code = (f) => { try { f(); return "no error"; } catch (e) { return e.code; } };
            const material = D.materials.new("gal_muted");
            material.use_nodes = true;
            const tree = material.node_tree;
            const rgb = tree.nodes.new("ShaderNodeRGB");
            const socket = tree.nodes.get("Principled BSDF").inputs.get(0);
            const link = tree.links.new(rgb.outputs.get(0), socket);
            const linked = code(() => { socket.default_value = [1, 0, 0, 1]; });
            link.is_muted = true;
            const muted = code(() => { socket.default_value = [1, 0, 0, 1]; });
            return {linked, muted, value: socket.default_value[0]};
            "#,
        );
        assert_eq!(out["linked"], json!("RNA_LINKED"), "{out}");
        assert_eq!(out["muted"], json!("no error"), "{out}");
        assert_eq!(out["value"].as_f64(), Some(1.0), "{out}");

        // driver_add handles stay valid across epoch bumps (no manual re-fetch needed).
        let out = s.run(
            r#"
            const ob = D.objects.new("gal_drv_persist", null);
            C.scene.collection.objects.link(ob);
            const d = ob.driver_add("location", 0);
            d.driver.expression = "2.0";
            d.mute = true;
            const m = ob.driver_add("rotation_euler", -1);
            m[0].driver.expression = "0.1";
            m[1].driver.expression = "0.2";
            m[2].driver.expression = "0.3";
            return {
              single: [d.driver.expression, d.mute],
              multi: [m[0].driver.expression, m[1].driver.expression, m[2].driver.expression],
            };
            "#,
        );
        assert_eq!(out["single"], json!(["2.0", true]), "{out}");
        assert_eq!(out["multi"], json!(["0.1", "0.2", "0.3"]), "{out}");

        // An F-curve with no keys animates nothing: a write under it is not an overwritten
        // animation, so the run keeps it.
        let out = s.run(
            r#"
            const ob = D.objects.new("gal_idle", null);
            C.scene.collection.objects.link(ob);
            ob.animation_data_create();
            ob.animation_data.action = D.actions.new("gal_empty");
            ob.animation_data.action.fcurve_ensure_for_datablock(ob, "location", {index: 0});
            ob.location.x = 5;
            return ob.location.x;
            "#,
        );
        assert_eq!(
            out.as_f64(),
            Some(5.0),
            "an empty F-curve animates nothing: {out}"
        );
    });
}

/// The members a fresh agent reached for: `Object.children`, iterating a live vector proxy,
/// a plain array through `foreach_set`/`foreach_get`, and ShaderNodeMix's polymorphic sockets
/// (`.get('A_Color')` is null; the enabled `.get('A')` is A_Color).
#[test]
fn object_children_vectors_and_mix_socket_identifiers() {
    shared_engine(false, |eng| {
        if !rna_available() {
            return;
        }
        let mut s = Session::new(eng, "teartest-step1-rna-children");
        let out = s.run(
            r#"
            const parent = D.objects.new("kids_parent", null);
            C.scene.collection.objects.link(parent);
            const a = D.objects.new("kids_a", null);
            const b = D.objects.new("kids_b", null);
            const other = D.objects.new("kids_other", null);
            C.scene.collection.objects.link(a);
            C.scene.collection.objects.link(b);
            C.scene.collection.objects.link(other);
            a.parent = parent;
            b.parent = parent;
            parent.location = [1, 2, 3];
            const children = parent.children.map((o) => o.name).sort();
            const no_children = other.children.length;
            const spread = [...parent.location];
            const iterated = [];
            for (const x of parent.location) iterated.push(x);

            const mesh = D.meshes.new("kids_me");
            mesh.from_pydata([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [], [[0, 1, 2]]);
            const co = new Array(mesh.vertices.length * 3).fill(0);
            const set_return = mesh.vertices.foreach_set("co", [0, 0, 0, 2, 0, 0, 0, 2, 0]);
            const get_return = mesh.vertices.foreach_get("co", co);
            const plain = co.map((n) => Math.round(n * 1000) / 1000);
            const image = D.images.new("kids_img", 2, 2);
            image.pixels[0] = 0.5;
            const pixels = [...image.pixels];

            const material = D.materials.new("kids_mat");
            material.use_nodes = true;
            const mix = material.node_tree.nodes.new("ShaderNodeMix");
            mix.data_type = "RGBA";
            mix.inputs.get("A").default_value = [0.25, 0.5, 0.75, 1];
            const stored = mix.inputs.get("A").default_value;
            return {
              children, no_children, spread, iterated, plain,
              returns: [set_return === undefined, get_return === undefined],
              pixels: [pixels.length, pixels[0]],
              identifier: mix.inputs.get("A").identifier,
              by_get: mix.inputs.get("A_Color"),
              output: mix.outputs.get("Result").identifier,
              stored: [stored[0], stored[1], stored[2], stored[3]],
            };
            "#,
        );
        assert_eq!(out["children"], json!(["kids_a", "kids_b"]), "{out}");
        assert_eq!(out["no_children"], json!(0), "{out}");
        assert_eq!(out["spread"], json!([1, 2, 3]), "{out}");
        assert_eq!(out["iterated"], json!([1, 2, 3]), "{out}");
        assert_eq!(
            out["plain"],
            json!([0, 0, 0, 2, 0, 0, 0, 2, 0]),
            "a plain array sets and gets through in place: {out}"
        );
        assert_eq!(out["returns"], json!([true, true]), "{out}");
        assert_eq!(
            out["pixels"][0],
            json!(16),
            "a dynamic array iterates too: {out}"
        );
        assert!(
            (out["pixels"][1].as_f64().expect("number") - 0.5).abs() < 0.01,
            "a dynamic array reads back: {out}"
        );
        assert_eq!(out["identifier"], json!("A_Color"), "{out}");
        assert_eq!(out["output"], json!("Result_Color"), "{out}");
        assert_eq!(out["by_get"], Value::Null, "{out}");
        assert_eq!(out["stored"], json!([0.25, 0.5, 0.75, 1]), "{out}");
    });
}

/// Stock bpy's sequence forms: `foreach_get`/`foreach_set` take a plain JS array as well as a
/// typed array (the array is filled in place and the call returns undefined), `Object.bound_box`
/// is 8 `[x, y, z]` corners, and a ShaderNodeMix's polymorphic sockets are read by name.
#[test]
fn plain_arrays_foreach_and_bound_box_and_mix_sockets_match_bpy() {
    shared_engine(false, |eng| {
        if !rna_available() {
            return;
        }
        let mut s = Session::new(eng, "teartest-step1-rna-plain");
        let out = s.run(
            r#"
            const code = (f) => { try { f(); return "no error"; } catch (e) { return (e.code ? e.code : e.name) + ": " + e.message; } };
            const me = D.meshes.new("plain_me");
            me.from_pydata([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], [], [[0, 1, 2], [0, 2, 3]]);

            me.vertices.foreach_set("co", [-1, -1, 0, 2, -1, 0, 2, 3, 0, -1, 3, 0]);
            const co = new Array(me.vertices.length * 3).fill(0);
            const co_ret = me.vertices.foreach_get("co", co);

            const ob = D.objects.new("plain_ob", me);
            C.scene.collection.objects.link(ob);

            me.polygons.foreach_set("material_index", [0, 1]);
            const indices = new Array(me.polygons.length).fill(0);
            const indices_ret = me.polygons.foreach_get("material_index", indices);

            me.polygons.foreach_set("use_smooth", [false, true]);
            const smooth = new Array(me.polygons.length).fill(false);
            me.polygons.foreach_get("use_smooth", smooth);

            const img = D.images.new("plain_img", 2, 2);
            img.pixels.foreach_set([1, 0, 0, 0.5, 0, 1, 0, 0.5, 0, 0, 1, 0.5, 1, 1, 1, 0.5]);
            const pixels = new Array(img.pixels.length).fill(0);
            const pixels_ret = img.pixels.foreach_get(pixels);

            ob.animation_data_create();
            ob.animation_data.action = D.actions.new("plain_act");
            const fc = ob.animation_data.action.fcurve_ensure_for_datablock(ob, "location", {index: 0});
            fc.keyframe_points.add(2);
            fc.keyframe_points.foreach_set("co", [1, 0, 24, 3]);
            const keys = new Array(fc.keyframe_points.length * 2).fill(0);
            fc.keyframe_points.foreach_get("co", keys);

            const nan = code(() => me.vertices.foreach_set("co", [0, 0, NaN, 1, 0, 0, 0, 1, 0, 0, 0, 0]));
            const inf = code(() => img.pixels.foreach_set([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, Infinity]));
            const not_seq = [
              code(() => me.vertices.foreach_set("co", 5)),
              code(() => me.vertices.foreach_get("co", {})),
              code(() => img.pixels.foreach_set("nope")),
              code(() => me.polygons.foreach_get("use_smooth", null)),
            ];

            const cube = D.meshes.new("bb_me");
            cube.from_pydata(
              [[-1, -1, -1], [-1, -1, 1], [-1, 1, 1], [-1, 1, -1],
               [1, -1, -1], [1, -1, 1], [1, 1, 1], [1, 1, -1]],
              [],
              [[0, 1, 2, 3], [4, 7, 6, 5], [0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]]);
            const box = D.objects.new("bb_ob", cube);
            C.scene.collection.objects.link(box);
            box.location = [10, 20, 30];
            C.view_layer.update();
            const bb = box.bound_box;
            const corner = Matrix(box.matrix_world).matmul(Vector(bb[0]));

            return {
              co, co_ret: co_ret === undefined,
              indices, indices_ret: indices_ret === undefined,
              smooth,
              pixels: pixels.map((n) => Math.round(n * 100) / 100), pixels_ret: pixels_ret === undefined,
              keys,
              nan, inf, not_seq,
              bb_len: bb.length,
              bb_corner_lens: bb.map((c) => c.length),
              bb_corners: bb.map((c) => c.map((n) => Math.round(n * 1000) / 1000)),
              corner: [corner.x, corner.y, corner.z],
            };
            "#,
        );
        assert_eq!(
            out["co"],
            json!([-1, -1, 0, 2, -1, 0, 2, 3, 0, -1, 3, 0]),
            "float vertices: {out}"
        );
        assert_eq!(out["co_ret"], json!(true), "{out}");
        assert_eq!(out["indices"], json!([0, 1]), "int material_index: {out}");
        assert_eq!(out["indices_ret"], json!(true), "{out}");
        assert_eq!(
            out["smooth"],
            json!([false, true]),
            "bool use_smooth: {out}"
        );
        assert_eq!(
            out["pixels"],
            json!([1, 0, 0, 0.5, 0, 1, 0, 0.5, 0, 0, 1, 0.5, 1, 1, 1, 0.5]),
            "dynamic Image.pixels: {out}"
        );
        assert_eq!(out["pixels_ret"], json!(true), "{out}");
        assert_eq!(out["keys"], json!([1, 0, 24, 3]), "fcurve co: {out}");
        assert!(
            out["nan"].as_str().unwrap_or("").starts_with("RNA_VALUE"),
            "NaN in a plain float array is refused: {out}"
        );
        assert!(
            out["inf"].as_str().unwrap_or("").starts_with("RNA_VALUE"),
            "Infinity in a plain float array is refused: {out}"
        );
        for message in out["not_seq"].as_array().expect("not_seq") {
            let message = message.as_str().unwrap_or_else(|| panic!("{out}"));
            assert!(
                message.starts_with("TypeError: "),
                "a non-sequence raises TypeError: {out}"
            );
        }
        assert_eq!(out["bb_len"], json!(8), "8 bound_box corners: {out}");
        assert_eq!(
            out["bb_corner_lens"],
            json!([3, 3, 3, 3, 3, 3, 3, 3]),
            "{out}"
        );
        assert_eq!(
            out["bb_corners"],
            json!([
                [-1, -1, -1],
                [-1, -1, 1],
                [-1, 1, 1],
                [-1, 1, -1],
                [1, -1, -1],
                [1, -1, 1],
                [1, 1, 1],
                [1, 1, -1]
            ]),
            "Blender's unit-cube corner order: {out}"
        );
        assert_eq!(out["corner"], json!([9, 19, 29]), "{out}");
    });
}

/// schema.describe reports a property's RNA metadata as bpy's Property does: its subtype, its
/// default (a list for an array), its hard and soft ranges, and a pointer's fixed type.
#[test]
fn schema_describe_reports_subtype_default_and_ranges() {
    shared_engine(false, |eng| {
        if !rna_available() {
            return;
        }
        let mut s = Session::new(eng, "teartest-step1-rna-schema-meta");
        let object = s.describe("Object");
        let location = property(&object, "location");
        assert_eq!(location["subtype"], json!("TRANSLATION"), "{location}");
        assert_eq!(location["default"], json!([0.0, 0.0, 0.0]), "{location}");
        assert_eq!(
            property(&object, "scale")["default"],
            json!([1.0, 1.0, 1.0])
        );
        assert_eq!(property(&object, "parent")["fixed_type"], json!("Object"));
        assert_eq!(
            property(&object, "modifiers")["fixed_type"],
            json!("Modifier")
        );

        let camera = s.describe("Camera");
        let lens = property(&camera, "lens");
        assert_eq!(lens["subtype"], json!("DISTANCE_CAMERA"), "{lens}");
        assert_eq!(lens["default"], json!(50.0), "{lens}");
        assert_eq!(lens["hard_min"], json!(1.0), "{lens}");
        assert_eq!(lens["soft_min"], json!(1.0), "{lens}");
        assert_eq!(lens["soft_max"], json!(5000.0), "{lens}");
        assert_eq!(property(&camera, "sensor_fit")["default"], json!("AUTO"));
        assert_eq!(property(&camera, "type")["default"], json!("PERSP"));

        let render = s.describe("RenderSettings");
        let percentage = property(&render, "resolution_percentage");
        assert_eq!(percentage["subtype"], json!("PERCENTAGE"), "{percentage}");
        assert_eq!(percentage["hard_min"], json!(1), "{percentage}");
    });
}

/// bpy_struct.path_from_id(property) and bpy_prop_collection.path_from_id(): the data path from
/// the ID, with bpy's errors for an ID itself (it has no path from itself) and for an unknown
/// property. Expected values are Blender 5.2.1's bpy for the same calls.
#[test]
fn path_from_id_matches_bpy() {
    shared_engine(false, |eng| {
        if !rna_available() {
            return;
        }
        let mut s = Session::new(eng, "teartest-step1-rna-path-from-id");
        let out = s.run(
            r#"
            const ob = D.objects.new("Cube", D.meshes.new("Cube"));
            C.scene.collection.objects.link(ob);
            const mod = ob.modifiers.new("Bevel", "BEVEL");
            const fail = (f) => { try { f(); return "no error"; } catch (e) { return [e.code, e.message]; } };
            return {
              id: fail(() => ob.path_from_id()),
              modifier: D.objects["Cube"].modifiers[0].path_from_id(),
              prop: mod.path_from_id("show_viewport"),
              id_prop: ob.path_from_id("location"),
              collection: ob.modifiers.path_from_id(),
              scene_sub: C.scene.render.path_from_id("resolution_x"),
              unknown: fail(() => mod.path_from_id("nope")),
            };
            "#,
        );
        assert_eq!(
            out["id"],
            json!([
                "RNA_ERROR",
                "Object.path_from_id() does not support path creation for this type"
            ]),
            "{out}"
        );
        assert_eq!(out["modifier"], json!("modifiers[\"Bevel\"]"), "{out}");
        assert_eq!(
            out["prop"],
            json!("modifiers[\"Bevel\"].show_viewport"),
            "{out}"
        );
        assert_eq!(out["id_prop"], json!("location"), "{out}");
        assert_eq!(out["collection"], json!("modifiers"), "{out}");
        assert_eq!(out["scene_sub"], json!("render.resolution_x"), "{out}");
        assert_eq!(out["unknown"][0], json!("RNA_TYPE"), "{out}");
        assert_eq!(
            out["unknown"][1],
            json!("BevelModifier.path_from_id(\"nope\") not found"),
            "{out}"
        );
    });
}
