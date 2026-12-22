//! W5 regression tests: Blender 5.3 shader node sockets, camera DOF access and
//! animation, Cycles material settings, and BSG1 lowering.

use crate::support::{NativeEngine, shared_engine};
use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, CommandError};
use ba_spec::SpecRegistry;
use serde_json::{Value, json};

struct Session<'a> {
    eng: &'a mut NativeEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    cfg: BaConfig,
}

impl<'a> Session<'a> {
    fn new(eng: &'a mut NativeEngine) -> Self {
        let mut session = Self {
            eng,
            handlers: HandlerRegistry::new(),
            specs: SpecRegistry::load_all(),
            state: SessionState::new("teartest-mm-r2-w5"),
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

    fn run(&mut self, code: &str) -> Value {
        self.ok("script.run", json!({"code": code}))["result"].take()
    }
}

fn close_value(got: &Value, want: &Value) -> bool {
    match (got, want) {
        (Value::Number(a), Value::Number(b)) => {
            let (Some(a), Some(b)) = (a.as_f64(), b.as_f64()) else {
                return false;
            };
            (a - b).abs() < 1e-4
        }
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| close_value(x, y))
        }
        _ => got == want,
    }
}

type SocketRow<'a> = (&'a str, &'a str, &'a str, Option<Value>);

fn assert_sockets(got: &Value, want: &[SocketRow<'_>], with_defaults: bool, label: &str) {
    let list = got
        .as_array()
        .unwrap_or_else(|| panic!("{label}: sockets are not an array: {got}"));
    assert_eq!(list.len(), want.len(), "{label}: {got}");
    for (index, (row, want)) in list.iter().zip(want).enumerate() {
        let (name, identifier, bl_idname, default) = want;
        assert_eq!(row["name"], json!(name), "{label}[{index}]: {row}");
        assert_eq!(
            row["identifier"],
            json!(identifier),
            "{label}[{index}]: {row}"
        );
        assert_eq!(
            row["bl_idname"],
            json!(bl_idname),
            "{label}[{index}]: {row}"
        );
        if with_defaults && let Some(default) = default {
            assert!(
                close_value(&row["default_value"], default),
                "{label}[{index}] {name} default: got {} want {default}",
                row["default_value"]
            );
        }
    }
}

#[test]
fn nodes_new_full_blender_5_3_sockets_and_bsg1_lowering() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let out = s.run(
            r#"
            const specs = [
              {key: "refraction", idname: "ShaderNodeBsdfRefraction", out: "BSDF"},
              {key: "anisotropic", idname: "ShaderNodeBsdfAnisotropic", out: "BSDF"},
              {key: "translucent", idname: "ShaderNodeBsdfTranslucent", out: "BSDF"},
              {key: "camera", idname: "ShaderNodeCameraData", out: "View Distance"},
              {key: "geometry", idname: "ShaderNodeNewGeometry", out: "Normal"},
              {key: "map_range", idname: "ShaderNodeMapRange", out: "Result"},
              {key: "principled", idname: "ShaderNodeBsdfPrincipled", out: "BSDF"},
            ];
            const socketInfo = (list, defaults) => [...list].map((s) => ({
              name: s.name,
              identifier: s.identifier,
              bl_idname: s.bl_idname,
              default_value: defaults
                ? (typeof s.default_value === "number" || typeof s.default_value === "boolean"
                    ? s.default_value
                    : (s.default_value && typeof s.default_value.toArray === "function"
                        ? s.default_value.toArray()
                        : s.default_value))
                : null,
              ...(defaults ? {min_value: s.min_value, max_value: s.max_value} : {}),
            }));
            const built = {};
            for (const spec of specs) {
              const mat = D.materials.new("Node_" + spec.key);
              const nt = mat.node_tree;
              nt.nodes.clear();
              const output = nt.nodes.new("ShaderNodeOutputMaterial");
              const node = nt.nodes.new(spec.idname);
              nt.links.new(node.outputs.get(spec.out), output.inputs.get("Surface"));
              built[spec.key] = {
                name: node.name,
                bl_idname: node.bl_idname,
                inputs: socketInfo(node.inputs, true),
                outputs: socketInfo(node.outputs, false),
              };
            }
            const tree = D.node_groups.new("NodeProps", "ShaderNodeTree");
            const map = tree.nodes.new("ShaderNodeMapRange");
            const mapProps = [map.clamp, map.interpolation_type, map.data_type];
            map.clamp = false;
            map.interpolation_type = "SMOOTHSTEP";
            map.data_type = "FLOAT_VECTOR";
            const mapPropsAfter = [map.clamp, map.interpolation_type, map.data_type];
            const refr = tree.nodes.new("ShaderNodeBsdfRefraction");
            const refrBefore = refr.distribution;
            const refrInvalid = (() => { try { refr.distribution = "NOPE"; return "no error"; } catch (e) { return e.code; } })();
            refr.distribution = "GGX";
            const refrAfter = refr.distribution;
            const aniso = tree.nodes.new("ShaderNodeBsdfAnisotropic");
            const anisoBefore = aniso.distribution;
            aniso.distribution = "ASHIKHMIN_SHIRLEY";
            const anisoAfter = aniso.distribution;
            const principled = tree.nodes.new("ShaderNodeBsdfPrincipled");
            const principledProps = [principled.distribution, principled.subsurface_method];
            principled.distribution = "GGX";
            principled.subsurface_method = "BURLEY";
            const principledAfter = [principled.distribution, principled.subsurface_method];
            return {
              built, mapProps, mapPropsAfter, refrBefore, refrInvalid, refrAfter,
              anisoBefore, anisoAfter, principledProps, principledAfter,
            };
            "#,
        );

        // --- Vertex/fragment node sockets match the Blender 5.3 oracle.
        let refraction = &out["built"]["refraction"];
        assert_eq!(refraction["name"], json!("Refraction BSDF"), "{out}");
        assert_eq!(refraction["bl_idname"], json!("ShaderNodeBsdfRefraction"));
        assert_sockets(
            &refraction["inputs"],
            &[
                (
                    "Color",
                    "Color",
                    "NodeSocketColor",
                    Some(json!([1.0, 1.0, 1.0, 1.0])),
                ),
                (
                    "Roughness",
                    "Roughness",
                    "NodeSocketFloatFactor",
                    Some(json!(0.0)),
                ),
                ("IOR", "IOR", "NodeSocketFloat", Some(json!(1.45))),
                (
                    "Normal",
                    "Normal",
                    "NodeSocketVector",
                    Some(json!([0.0, 0.0, 0.0])),
                ),
                ("Weight", "Weight", "NodeSocketFloat", Some(json!(0.0))),
            ],
            true,
            "refraction.inputs",
        );
        assert_sockets(
            &refraction["outputs"],
            &[("BSDF", "BSDF", "NodeSocketShader", None)],
            false,
            "refraction.outputs",
        );
        assert!(
            close_value(&refraction["inputs"][1]["min_value"], &json!(0.0)),
            "{out}"
        );
        assert!(
            close_value(&refraction["inputs"][1]["max_value"], &json!(1.0)),
            "{out}"
        );
        assert!(
            close_value(&refraction["inputs"][2]["min_value"], &json!(0.0)),
            "{out}"
        );
        assert!(
            close_value(&refraction["inputs"][2]["max_value"], &json!(1000.0)),
            "{out}"
        );

        let anisotropic = &out["built"]["anisotropic"];
        assert_eq!(anisotropic["name"], json!("Glossy BSDF"), "{out}");
        assert_eq!(anisotropic["bl_idname"], json!("ShaderNodeBsdfAnisotropic"));
        assert_sockets(
            &anisotropic["inputs"],
            &[
                (
                    "Color",
                    "Color",
                    "NodeSocketColor",
                    Some(json!([0.8, 0.8, 0.8, 1.0])),
                ),
                (
                    "Roughness",
                    "Roughness",
                    "NodeSocketFloatFactor",
                    Some(json!(0.5)),
                ),
                (
                    "Anisotropy",
                    "Anisotropy",
                    "NodeSocketFloat",
                    Some(json!(0.0)),
                ),
                (
                    "Rotation",
                    "Rotation",
                    "NodeSocketFloatFactor",
                    Some(json!(0.0)),
                ),
                (
                    "Normal",
                    "Normal",
                    "NodeSocketVector",
                    Some(json!([0.0, 0.0, 0.0])),
                ),
                (
                    "Tangent",
                    "Tangent",
                    "NodeSocketVector",
                    Some(json!([0.0, 0.0, 0.0])),
                ),
                ("Weight", "Weight", "NodeSocketFloat", Some(json!(0.0))),
            ],
            true,
            "anisotropic.inputs",
        );
        assert_sockets(
            &anisotropic["outputs"],
            &[("BSDF", "BSDF", "NodeSocketShader", None)],
            false,
            "anisotropic.outputs",
        );
        assert!(
            close_value(&anisotropic["inputs"][2]["min_value"], &json!(-0.99)),
            "{out}"
        );
        assert!(
            close_value(&anisotropic["inputs"][2]["max_value"], &json!(0.99)),
            "{out}"
        );

        let translucent = &out["built"]["translucent"];
        assert_eq!(translucent["name"], json!("Translucent BSDF"), "{out}");
        assert_sockets(
            &translucent["inputs"],
            &[
                (
                    "Color",
                    "Color",
                    "NodeSocketColor",
                    Some(json!([0.8, 0.8, 0.8, 1.0])),
                ),
                (
                    "Normal",
                    "Normal",
                    "NodeSocketVector",
                    Some(json!([0.0, 0.0, 0.0])),
                ),
                ("Weight", "Weight", "NodeSocketFloat", Some(json!(0.0))),
            ],
            true,
            "translucent.inputs",
        );
        assert_sockets(
            &translucent["outputs"],
            &[("BSDF", "BSDF", "NodeSocketShader", None)],
            false,
            "translucent.outputs",
        );

        let camera = &out["built"]["camera"];
        assert_eq!(camera["name"], json!("Camera Data"), "{out}");
        assert_eq!(camera["inputs"].as_array().unwrap().len(), 0, "{out}");
        assert_sockets(
            &camera["outputs"],
            &[
                ("View Vector", "View Vector", "NodeSocketVector", None),
                ("View Z Depth", "View Z Depth", "NodeSocketFloat", None),
                ("View Distance", "View Distance", "NodeSocketFloat", None),
            ],
            false,
            "camera.outputs",
        );

        let geometry = &out["built"]["geometry"];
        assert_eq!(geometry["name"], json!("Geometry"), "{out}");
        assert_eq!(geometry["inputs"].as_array().unwrap().len(), 0, "{out}");
        assert_sockets(
            &geometry["outputs"],
            &[
                ("Position", "Position", "NodeSocketVector", None),
                ("Normal", "Normal", "NodeSocketVector", None),
                ("Tangent", "Tangent", "NodeSocketVector", None),
                ("True Normal", "True Normal", "NodeSocketVector", None),
                ("Incoming", "Incoming", "NodeSocketVector", None),
                ("Parametric", "Parametric", "NodeSocketVector", None),
                ("Backfacing", "Backfacing", "NodeSocketFloat", None),
                ("Pointiness", "Pointiness", "NodeSocketFloat", None),
                (
                    "Random Per Island",
                    "Random Per Island",
                    "NodeSocketFloat",
                    None,
                ),
            ],
            false,
            "geometry.outputs",
        );

        let map_range = &out["built"]["map_range"];
        assert_eq!(map_range["name"], json!("Map Range"), "{out}");
        assert_sockets(
            &map_range["inputs"],
            &[
                ("Value", "Value", "NodeSocketFloat", Some(json!(1.0))),
                ("From Min", "From Min", "NodeSocketFloat", Some(json!(0.0))),
                ("From Max", "From Max", "NodeSocketFloat", Some(json!(1.0))),
                ("To Min", "To Min", "NodeSocketFloat", Some(json!(0.0))),
                ("To Max", "To Max", "NodeSocketFloat", Some(json!(1.0))),
                ("Steps", "Steps", "NodeSocketFloat", Some(json!(4.0))),
                (
                    "Vector",
                    "Vector",
                    "NodeSocketVector",
                    Some(json!([0.0, 0.0, 0.0])),
                ),
                (
                    "From Min",
                    "From_Min_FLOAT3",
                    "NodeSocketVector",
                    Some(json!([0.0, 0.0, 0.0])),
                ),
                (
                    "From Max",
                    "From_Max_FLOAT3",
                    "NodeSocketVector",
                    Some(json!([1.0, 1.0, 1.0])),
                ),
                (
                    "To Min",
                    "To_Min_FLOAT3",
                    "NodeSocketVector",
                    Some(json!([0.0, 0.0, 0.0])),
                ),
                (
                    "To Max",
                    "To_Max_FLOAT3",
                    "NodeSocketVector",
                    Some(json!([1.0, 1.0, 1.0])),
                ),
                (
                    "Steps",
                    "Steps_FLOAT3",
                    "NodeSocketVector",
                    Some(json!([4.0, 4.0, 4.0])),
                ),
            ],
            true,
            "map_range.inputs",
        );
        assert_sockets(
            &map_range["outputs"],
            &[
                ("Result", "Result", "NodeSocketFloat", None),
                ("Vector", "Vector", "NodeSocketVector", None),
            ],
            false,
            "map_range.outputs",
        );

        let principled = &out["built"]["principled"];
        assert_eq!(principled["name"], json!("Principled BSDF"), "{out}");
        assert_eq!(principled["inputs"].as_array().unwrap().len(), 34, "{out}");
        assert_sockets(
            &principled["inputs"],
            &[
                (
                    "Base Color",
                    "Base Color",
                    "NodeSocketColor",
                    Some(json!([0.8, 0.8, 0.8, 1.0])),
                ),
                (
                    "Metallic",
                    "Metallic",
                    "NodeSocketFloatFactor",
                    Some(json!(0.0)),
                ),
                (
                    "Roughness",
                    "Roughness",
                    "NodeSocketFloatFactor",
                    Some(json!(0.5)),
                ),
                ("IOR", "IOR", "NodeSocketFloat", Some(json!(1.5))),
                ("Alpha", "Alpha", "NodeSocketFloatFactor", Some(json!(1.0))),
                (
                    "Thin Wall",
                    "Thin Wall",
                    "NodeSocketBool",
                    Some(json!(false)),
                ),
                (
                    "Normal",
                    "Normal",
                    "NodeSocketVector",
                    Some(json!([0.0, 0.0, 0.0])),
                ),
                ("Weight", "Weight", "NodeSocketFloat", Some(json!(0.0))),
                (
                    "Diffuse Roughness",
                    "Diffuse Roughness",
                    "NodeSocketFloatFactor",
                    Some(json!(0.0)),
                ),
                (
                    "Subsurface Weight",
                    "Subsurface Weight",
                    "NodeSocketFloatFactor",
                    Some(json!(0.0)),
                ),
                (
                    "Subsurface Radius",
                    "Subsurface Radius",
                    "NodeSocketVector",
                    Some(json!([1.0, 0.2, 0.1])),
                ),
                (
                    "Subsurface Scale",
                    "Subsurface Scale",
                    "NodeSocketFloatDistance",
                    Some(json!(0.005)),
                ),
                (
                    "Subsurface IOR",
                    "Subsurface IOR",
                    "NodeSocketFloatFactor",
                    Some(json!(1.4)),
                ),
                (
                    "Subsurface Anisotropy",
                    "Subsurface Anisotropy",
                    "NodeSocketFloatFactor",
                    Some(json!(0.0)),
                ),
                (
                    "Specular IOR Level",
                    "Specular IOR Level",
                    "NodeSocketFloatFactor",
                    Some(json!(0.5)),
                ),
                (
                    "Specular Tint",
                    "Specular Tint",
                    "NodeSocketColor",
                    Some(json!([1.0, 1.0, 1.0, 1.0])),
                ),
                (
                    "Anisotropic",
                    "Anisotropic",
                    "NodeSocketFloatFactor",
                    Some(json!(0.0)),
                ),
                (
                    "Anisotropic Rotation",
                    "Anisotropic Rotation",
                    "NodeSocketFloatFactor",
                    Some(json!(0.0)),
                ),
                (
                    "Tangent",
                    "Tangent",
                    "NodeSocketVector",
                    Some(json!([0.0, 0.0, 0.0])),
                ),
                (
                    "Transmission Weight",
                    "Transmission Weight",
                    "NodeSocketFloatFactor",
                    Some(json!(0.0)),
                ),
                (
                    "Transmission Dispersion Scale",
                    "Transmission Dispersion Scale",
                    "NodeSocketFloatFactor",
                    Some(json!(0.0)),
                ),
                (
                    "Transmission Dispersion Abbe Number",
                    "Transmission Dispersion Abbe Number",
                    "NodeSocketFloat",
                    Some(json!(20.0)),
                ),
                (
                    "Coat Weight",
                    "Coat Weight",
                    "NodeSocketFloatFactor",
                    Some(json!(0.0)),
                ),
                (
                    "Coat Roughness",
                    "Coat Roughness",
                    "NodeSocketFloatFactor",
                    Some(json!(0.03)),
                ),
                ("Coat IOR", "Coat IOR", "NodeSocketFloat", Some(json!(1.5))),
                (
                    "Coat Tint",
                    "Coat Tint",
                    "NodeSocketColor",
                    Some(json!([1.0, 1.0, 1.0, 1.0])),
                ),
                (
                    "Coat Normal",
                    "Coat Normal",
                    "NodeSocketVector",
                    Some(json!([0.0, 0.0, 0.0])),
                ),
                (
                    "Sheen Weight",
                    "Sheen Weight",
                    "NodeSocketFloatFactor",
                    Some(json!(0.0)),
                ),
                (
                    "Sheen Roughness",
                    "Sheen Roughness",
                    "NodeSocketFloatFactor",
                    Some(json!(0.5)),
                ),
                (
                    "Sheen Tint",
                    "Sheen Tint",
                    "NodeSocketColor",
                    Some(json!([1.0, 1.0, 1.0, 1.0])),
                ),
                (
                    "Emission Color",
                    "Emission Color",
                    "NodeSocketColor",
                    Some(json!([1.0, 1.0, 1.0, 1.0])),
                ),
                (
                    "Emission Strength",
                    "Emission Strength",
                    "NodeSocketFloat",
                    Some(json!(0.0)),
                ),
                (
                    "Thin Film Thickness",
                    "Thin Film Thickness",
                    "NodeSocketFloatWavelength",
                    Some(json!(0.0)),
                ),
                (
                    "Thin Film IOR",
                    "Thin Film IOR",
                    "NodeSocketFloat",
                    Some(json!(1.33)),
                ),
            ],
            true,
            "principled.inputs",
        );
        assert_sockets(
            &principled["outputs"],
            &[("BSDF", "BSDF", "NodeSocketShader", None)],
            false,
            "principled.outputs",
        );

        assert_eq!(out["mapProps"], json!([true, "LINEAR", "FLOAT"]), "{out}");
        assert_eq!(
            out["mapPropsAfter"],
            json!([false, "SMOOTHSTEP", "FLOAT_VECTOR"]),
            "{out}"
        );
        assert_eq!(out["refrBefore"], json!("BECKMANN"), "{out}");
        assert_eq!(out["refrAfter"], json!("GGX"), "{out}");
        assert_eq!(out["refrInvalid"], json!("RNA_VALUE"), "{out}");
        assert_eq!(out["anisoBefore"], json!("MULTI_GGX"), "{out}");
        assert_eq!(out["anisoAfter"], json!("ASHIKHMIN_SHIRLEY"), "{out}");
        assert_eq!(
            out["principledProps"],
            json!(["MULTI_GGX", "RANDOM_WALK"]),
            "{out}"
        );
        assert_eq!(out["principledAfter"], json!(["GGX", "BURLEY"]), "{out}");

        // --- Every node lowers to a valid BSG1 material graph.
        let bsg = {
            let snapshot = s.eng.snapshot();
            ba_core::scene::rebuild(snapshot.as_ref()).expect("BSG1 snapshot rebuild")
        };
        let mut node_types = Vec::new();
        for graph in bsg.materials.values() {
            for node in graph.nodes.values() {
                node_types.push(node.ty);
            }
        }
        for expected in [
            "refraction_bsdf",
            "glossy_bsdf",
            "translucent_bsdf",
            "camera_info",
            "geometry",
            "map_range",
            "principled_bsdf",
        ] {
            assert!(
                node_types.contains(&expected),
                "missing BSG1 node {expected} in {node_types:?}"
            );
        }
        let refraction_graph = bsg
            .materials
            .values()
            .find(|g| g.nodes.values().any(|n| n.ty == "refraction_bsdf"))
            .unwrap();
        let refraction_bsg = refraction_graph
            .nodes
            .values()
            .find(|n| n.ty == "refraction_bsdf")
            .unwrap();
        assert_eq!(
            refraction_bsg.params.get("distribution"),
            Some(&ba_scene_graph::shader::Value::Enum("beckmann".into()))
        );
    });
}

#[test]
fn camera_data_dof_properties_animation_and_bsg1_focus() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let out = s.run(
            r#"
            const camData = D.cameras.new("DofCam");
            const cam = D.objects.new("Cam", camData);
            C.scene.collection.objects.link(cam);
            C.scene.camera = cam;
            const focus = D.objects.new("Focus", null);
            C.scene.collection.objects.link(focus);
            const defaults = {
              use_dof: camData.dof.use_dof,
              focus_distance: camData.dof.focus_distance,
              aperture_fstop: camData.dof.aperture_fstop,
              aperture_blades: camData.dof.aperture_blades,
              aperture_rotation: camData.dof.aperture_rotation,
              aperture_ratio: camData.dof.aperture_ratio,
              focus_object: camData.dof.focus_object,
            };
            camData.dof.use_dof = true;
            camData.dof.focus_distance = 3.5;
            camData.dof.aperture_fstop = 4.0;
            camData.dof.aperture_blades = 6;
            camData.dof.aperture_rotation = 0.5;
            camData.dof.aperture_ratio = 1.5;
            camData.dof.focus_object = focus;
            const written = {
              use_dof: camData.dof.use_dof,
              focus_distance: camData.dof.focus_distance,
              aperture_fstop: camData.dof.aperture_fstop,
              aperture_blades: camData.dof.aperture_blades,
              aperture_rotation: camData.dof.aperture_rotation,
              aperture_ratio: camData.dof.aperture_ratio,
              focus_object: camData.dof.focus_object === null ? null : camData.dof.focus_object.name,
            };
            camData.dof.focus_object = null;
            camData.dof.focus_distance = 2.0;
            camData.dof.keyframe_insert({data_path: "focus_distance", frame: 1});
            camData.dof.focus_distance = 8.0;
            camData.keyframe_insert("dof.focus_distance", -1, 10);
            camData.dof.aperture_fstop = 2.8;
            camData.keyframe_insert({data_path: "dof.aperture_fstop", frame: 1});
            camData.dof.aperture_fstop = 5.6;
            camData.dof.keyframe_insert("aperture_fstop", -1, 10);
            camData.dof.aperture_blades = 0;
            camData.dof.keyframe_insert("aperture_blades", -1, 1);
            camData.dof.aperture_blades = 8;
            camData.dof.keyframe_insert("aperture_blades", -1, 10);
            for (const fc of camData.animation_data.action.fcurves) {
              for (const kp of fc.keyframe_points) kp.interpolation = "LINEAR";
            }
            const toggle = D.cameras.new("ToggleCam");
            C.scene.collection.objects.link(D.objects.new("ToggleCam", toggle));
            toggle.dof.use_dof = true;
            toggle.dof.keyframe_insert("use_dof", -1, 1);
            toggle.dof.use_dof = false;
            toggle.dof.keyframe_insert("use_dof", -1, 10);
            const toggled = [];
            C.scene.frame_set(1);
            toggled.push(toggle.dof.use_dof);
            C.scene.frame_set(10);
            toggled.push(toggle.dof.use_dof);
            const samples = {};
            for (const frame of [1, 5, 10]) {
              C.scene.frame_set(frame);
              samples[frame] = {
                focus_distance: camData.dof.focus_distance,
                aperture_fstop: camData.dof.aperture_fstop,
                aperture_blades: camData.dof.aperture_blades,
              };
            }
            C.scene.frame_set(5);
            const inspected = (await ba.scene.object_inspect({name: "Cam"})).data.dof.focus_distance;
            const overview = (await ba.scene.inspect({})).cameras.find((c) => c.name === "Cam").dof.focus_distance;
            return {defaults, written, toggled, samples, inspected, overview};
            "#,
        );

        assert_eq!(out["defaults"]["use_dof"], json!(false), "{out}");
        assert!(
            close_value(&out["defaults"]["focus_distance"], &json!(10.0)),
            "{out}"
        );
        assert!(
            close_value(&out["defaults"]["aperture_fstop"], &json!(2.8)),
            "{out}"
        );
        assert_eq!(out["defaults"]["aperture_blades"], json!(0), "{out}");
        assert!(
            close_value(&out["defaults"]["aperture_rotation"], &json!(0.0)),
            "{out}"
        );
        assert!(
            close_value(&out["defaults"]["aperture_ratio"], &json!(1.0)),
            "{out}"
        );
        assert_eq!(out["defaults"]["focus_object"], Value::Null, "{out}");
        assert_eq!(out["written"]["use_dof"], json!(true), "{out}");
        assert!(
            close_value(&out["written"]["focus_distance"], &json!(3.5)),
            "{out}"
        );
        assert!(
            close_value(&out["written"]["aperture_fstop"], &json!(4.0)),
            "{out}"
        );
        assert_eq!(out["written"]["aperture_blades"], json!(6), "{out}");
        assert!(
            close_value(&out["written"]["aperture_rotation"], &json!(0.5)),
            "{out}"
        );
        assert!(
            close_value(&out["written"]["aperture_ratio"], &json!(1.5)),
            "{out}"
        );
        assert_eq!(out["written"]["focus_object"], json!("Focus"), "{out}");
        assert_eq!(out["toggled"], json!([true, false]), "{out}");
        assert!(
            close_value(&out["samples"]["1"]["focus_distance"], &json!(2.0)),
            "{out}"
        );
        assert!(
            close_value(&out["samples"]["10"]["focus_distance"], &json!(8.0)),
            "{out}"
        );
        let mid_focus = out["samples"]["5"]["focus_distance"]
            .as_f64()
            .expect("interpolated focus");
        assert!(mid_focus > 2.0 && mid_focus < 8.0, "{out}");
        assert!(
            close_value(&out["samples"]["1"]["aperture_fstop"], &json!(2.8)),
            "{out}"
        );
        assert!(
            close_value(&out["samples"]["10"]["aperture_fstop"], &json!(5.6)),
            "{out}"
        );
        let mid_fstop = out["samples"]["5"]["aperture_fstop"]
            .as_f64()
            .expect("interpolated f-stop");
        assert!(mid_fstop > 2.8 && mid_fstop < 5.6, "{out}");
        assert_eq!(out["samples"]["1"]["aperture_blades"], json!(0), "{out}");
        assert_eq!(out["samples"]["10"]["aperture_blades"], json!(8), "{out}");
        let mid_blades = out["samples"]["5"]["aperture_blades"]
            .as_i64()
            .expect("interpolated blades");
        assert!(mid_blades > 0 && mid_blades < 8, "{out}");
        assert!(
            close_value(&out["inspected"], &json!(mid_focus)),
            "object inspect focus: {out}"
        );
        assert!(
            close_value(&out["overview"], &json!(mid_focus)),
            "scene inspect focus: {out}"
        );

        let entity = s.eng.object_entity_id("Cam").expect("camera entity");
        for frame in [1, 5, 10] {
            let key = frame.to_string();
            let focus = out["samples"][&key]["focus_distance"]
                .as_f64()
                .expect("focus") as f32;
            let fstop = out["samples"][&key]["aperture_fstop"]
                .as_f64()
                .expect("fstop") as f32;
            let blades = out["samples"][&key]["aperture_blades"]
                .as_i64()
                .expect("blades") as u32;
            s.eng.frame_set(frame).expect("frame_set");
            let bsg = {
                let snapshot = s.eng.snapshot();
                ba_core::scene::rebuild(snapshot.as_ref()).expect("BSG1 snapshot")
            };
            let camera = bsg.cameras.get(&entity).expect("BSG1 camera");
            assert!(
                (camera.focus_m - focus).abs() < 1e-4,
                "frame {frame}: focus_m {} want {focus}",
                camera.focus_m
            );
            assert!(
                (camera.fstop - fstop).abs() < 1e-4,
                "frame {frame}: fstop {} want {fstop}",
                camera.fstop
            );
            assert_eq!(camera.blades, blades, "frame {frame}: blades");
        }
        let toggle = s.eng.object_entity_id("ToggleCam").expect("toggle camera");
        s.eng.frame_set(1).expect("frame_set");
        let bsg = {
            let snapshot = s.eng.snapshot();
            ba_core::scene::rebuild(snapshot.as_ref()).expect("BSG1 snapshot")
        };
        assert!(bsg.cameras.get(&toggle).expect("toggle camera").fstop > 0.0);
        s.eng.frame_set(10).expect("frame_set");
        let bsg = {
            let snapshot = s.eng.snapshot();
            ba_core::scene::rebuild(snapshot.as_ref()).expect("BSG1 snapshot")
        };
        assert_eq!(
            bsg.cameras.get(&toggle).expect("toggle camera").fstop,
            0.0,
            "animated use_dof=false disables the BSG1 aperture"
        );
    });
}

#[test]
fn material_cycles_emission_sampling_defaults_validation_and_persistence() {
    shared_engine(|eng| {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("cycles_material.blend");
        let mut s = Session::new(eng);
        let out = s.run(
            r#"
            const mat = D.materials.new("CycMat");
            const defaults = {
              emission_sampling: mat.cycles.emission_sampling,
              use_bump_map_correction: mat.cycles.use_bump_map_correction,
              displacement_method: mat.cycles.displacement_method,
              volume_sampling: mat.cycles.volume_sampling,
              volume_interpolation: mat.cycles.volume_interpolation,
              volume_step_rate: mat.cycles.volume_step_rate,
            };
            const values = [];
            for (const v of ["NONE", "AUTO", "FRONT", "BACK", "FRONT_BACK"]) {
              mat.cycles.emission_sampling = v;
              values.push(mat.cycles.emission_sampling);
            }
            mat.cycles.emission_sampling = "FRONT";
            const setFlag = (() => {
              try { mat.cycles.emission_sampling = "NOT_A_VALUE"; return "no error"; }
              catch (e) { return [e.code, e.message]; }
            })();
            const afterInvalid = mat.cycles.emission_sampling;
            mat.cycles.use_bump_map_correction = false;
            mat.cycles.displacement_method = "DISPLACEMENT";
            mat.cycles.volume_sampling = "DISTANCE";
            mat.cycles.volume_interpolation = "CUBIC";
            mat.cycles.volume_step_rate = 2.5;
            const me = D.meshes.new("CycMesh");
            me.from_pydata([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [], [[0, 1, 2]]);
            const ob = D.objects.new("CycObj", me);
            C.scene.collection.objects.link(ob);
            me.materials.append(mat);
            return {
              defaults, values, setFlag, afterInvalid,
              emission_sampling: mat.cycles.emission_sampling,
              use_bump_map_correction: mat.cycles.use_bump_map_correction,
              displacement_method: mat.cycles.displacement_method,
              volume_sampling: mat.cycles.volume_sampling,
              volume_interpolation: mat.cycles.volume_interpolation,
              volume_step_rate: mat.cycles.volume_step_rate,
              is_set: mat.cycles.is_property_set("emission_sampling"),
              name: mat.name,
            };
            "#,
        );
        assert_eq!(out["defaults"]["emission_sampling"], json!("AUTO"), "{out}");
        assert_eq!(
            out["defaults"]["use_bump_map_correction"],
            json!(true),
            "{out}"
        );
        assert_eq!(
            out["defaults"]["displacement_method"],
            json!("BUMP"),
            "{out}"
        );
        assert_eq!(
            out["defaults"]["volume_sampling"],
            json!("MULTIPLE_IMPORTANCE"),
            "{out}"
        );
        assert_eq!(
            out["defaults"]["volume_interpolation"],
            json!("LINEAR"),
            "{out}"
        );
        assert!(
            close_value(&out["defaults"]["volume_step_rate"], &json!(1.0)),
            "{out}"
        );
        assert_eq!(
            out["values"],
            json!(["NONE", "AUTO", "FRONT", "BACK", "FRONT_BACK"]),
            "{out}"
        );
        assert_eq!(out["setFlag"][0], json!("RNA_VALUE"), "{out}");
        assert_eq!(out["afterInvalid"], json!("FRONT"), "{out}");
        assert_eq!(out["emission_sampling"], json!("FRONT"), "{out}");
        assert_eq!(out["use_bump_map_correction"], json!(false), "{out}");
        assert_eq!(out["displacement_method"], json!("DISPLACEMENT"), "{out}");
        assert_eq!(out["volume_sampling"], json!("DISTANCE"), "{out}");
        assert_eq!(out["volume_interpolation"], json!("CUBIC"), "{out}");
        assert!(close_value(&out["volume_step_rate"], &json!(2.5)), "{out}");
        assert_eq!(out["is_set"], json!(true), "{out}");
        assert_eq!(out["name"], json!("CycMat"), "{out}");

        // The material still lowers cleanly with its cycles group present.
        let bsg = {
            let snapshot = s.eng.snapshot();
            ba_core::scene::rebuild(snapshot.as_ref()).expect("BSG1 snapshot")
        };
        assert!(
            bsg.materials
                .values()
                .any(|g| g.nodes.values().any(|n| n.ty == "principled_bsdf")),
            "material graph survived cycles settings"
        );

        s.ok("session.save", json!({"path": path}));
        s.ok("session.open", json!({"path": path}));
        let reopened = s.run(
            r#"
            const mat = D.materials.get("CycMat");
            const check = {};
            for (const v of ["NONE", "AUTO", "FRONT", "BACK", "FRONT_BACK"]) {
              mat.cycles.emission_sampling = v;
              check[v] = mat.cycles.emission_sampling;
            }
            mat.cycles.emission_sampling = "FRONT";
            return {
              check,
              emission_sampling: mat.cycles.emission_sampling,
              use_bump_map_correction: mat.cycles.use_bump_map_correction,
              displacement_method: mat.cycles.displacement_method,
              volume_sampling: mat.cycles.volume_sampling,
              volume_interpolation: mat.cycles.volume_interpolation,
              volume_step_rate: mat.cycles.volume_step_rate,
            };
            "#,
        );
        assert_eq!(
            reopened["check"],
            json!({
                "NONE": "NONE",
                "AUTO": "AUTO",
                "FRONT": "FRONT",
                "BACK": "BACK",
                "FRONT_BACK": "FRONT_BACK",
            }),
            "{reopened}"
        );
        assert_eq!(reopened["emission_sampling"], json!("FRONT"), "{reopened}");
        assert_eq!(
            reopened["use_bump_map_correction"],
            json!(false),
            "{reopened}"
        );
        assert_eq!(
            reopened["displacement_method"],
            json!("DISPLACEMENT"),
            "{reopened}"
        );
        assert_eq!(reopened["volume_sampling"], json!("DISTANCE"), "{reopened}");
        assert_eq!(
            reopened["volume_interpolation"],
            json!("CUBIC"),
            "{reopened}"
        );
        assert!(
            close_value(&reopened["volume_step_rate"], &json!(2.5)),
            "{reopened}"
        );
    });
}
