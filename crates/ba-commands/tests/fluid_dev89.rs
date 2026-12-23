//! Native fluid playback checks: shallow-water point attributes, 3D spray
//! droplets and rain.json solve, import and seek.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, CommandError};
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::{Value, json};
use std::path::Path;

struct Session {
    engine: NativeEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    config: BaConfig,
}

impl Session {
    fn new() -> Self {
        Self {
            engine: NativeEngine::init_default(true).expect("native engine"),
            handlers: HandlerRegistry::new(),
            specs: SpecRegistry::load_all(),
            state: SessionState::new("fluid-dev89"),
            config: BaConfig::default(),
        }
    }

    fn call(&mut self, command: &str, params: Value) -> Result<Value, CommandError> {
        self.handlers.dispatch(
            command,
            &params,
            &mut self.engine,
            &mut self.state,
            &mut self.config,
            &self.specs,
        )
    }

    fn script(&mut self, root: &Path, code: &str) -> Value {
        self.call("script.run", json!({"root": root, "code": code}))
            .unwrap_or_else(|error| panic!("script failed: {error:?}"))["result"]
            .clone()
    }
}

fn gpu_available() -> bool {
    ba_fluid_gpu::gpu_context::GpuContext::acquire().is_ok()
}

#[test]
fn shallow_water_solve_loads_every_point_attribute_into_script() {
    if !gpu_available() {
        return;
    }
    let root = tempfile::tempdir().unwrap();
    let mut session = Session::new();
    let result = session.script(
        root.path(),
        r#"
        await ba.fluid.solve({
            frames: 2, output_object: "Water", sequence_dir: "water-cache",
            playback: "none", layers: ["shallow_water"],
            shallow_water: {
                resolution: [24, 24], origin_xy: [-0.12, -0.12],
                size_xy: [0.24, 0.24], surface_z: 0.01, base_depth_m: 0.01,
                capillary: {
                    rain: { rate_mm_hr: 200.0, drop_radius_m: 0.002,
                        seed: 3, start_frame: 1, end_frame: 2 },
                    drops: [{
                        frame: 1, center: [0.0, 0.0], radius_m: 0.03,
                        impulse_m_s: -1.5, volume_ml: 0.05
                    }]
                }
            }
        });
        const seek = await ba.fluid.load_sequence_frame({
            sequence_dir: "water-cache", frame: 2, layer: "shallow_water",
            object: "Seek"
        });
        const mesh = D.objects.get("Seek").data;
        const attr = (name) => {
            const a = mesh.attributes.get(name);
            if (!a) throw Error("missing attribute " + name);
            return a.data;
        };
        const scalar = (name) => Math.max(...Array.from(attr(name), v => v.value));
        const vector = (name) => Math.max(...Array.from(attr(name), v =>
            Math.hypot(v.vector[0], v.vector[1], v.vector[2])));
        return {
            seek,
            thickness: scalar("thickness"),
            wet_mask: scalar("wet_mask"),
            height: scalar("height"),
            foam: scalar("foam"),
            velocity: vector("velocity"),
            custom_normal: vector("custom_normal")
        };
        "#,
    );
    assert_eq!(
        result["seek"]["attributes"],
        json!([
            "custom_normal", "velocity", "height", "thickness",
            "wet_mask", "foam", "flow_a", "flow_b", "flow_mix",
            "ripple", "capillary", "bed"
        ])
    );
    assert!(result["seek"]["vertices"].as_u64().unwrap() > 0, "{result}");
    assert!(result["seek"]["triangles"].as_u64().unwrap() > 0, "{result}");
    for name in [
        "thickness",
        "wet_mask",
        "height",
        "foam",
        "velocity",
        "custom_normal",
    ] {
        let value = result[name]
            .as_f64()
            .unwrap_or_else(|| panic!("{name}: {result}"));
        assert!(value.is_finite() && value > 0.0, "{name}: {value} in {result}");
    }
    // Seeking across frames with different vertex counts leaves every
    // attribute at the mesh's current vertex count.
    let resized = session.script(
        root.path(),
        r#"
        const frames = [];
        for (const frame of [1, 2, 1]) {
            const seek = await ba.fluid.load_sequence_frame({
                sequence_dir: "water-cache", frame,
                layer: "shallow_water", object: "Seek"
            });
            const mesh = D.objects.get("Seek").data;
            const names = ["thickness", "wet_mask", "height", "foam",
                "velocity", "custom_normal"];
            for (const name of names) {
                const a = mesh.attributes.get(name);
                if (!a || a.data.length !== mesh.vertices.length)
                    throw Error("wrong attribute " + name + " at frame " + frame);
            }
            frames.push([frame, seek.vertices]);
        }
        return frames;
        "#,
    );
    assert_eq!(resized.as_array().unwrap().len(), 3);
}

#[test]
fn spray_solve_seeks_as_3d_droplets_with_particle_attributes() {
    if !gpu_available() {
        return;
    }
    let root = tempfile::tempdir().unwrap();
    let mut session = Session::new();
    let result = session.script(
        root.path(),
        r#"
        await ba.fluid.solve({
            preset: "water", resolution: [40, 40, 40], fps: 60,
            domain_min: [-0.5, -0.5, 0.0], domain_max: [0.5, 0.5, 1.0],
            max_particles: 20000,
            emitters: [{
                shape: { type: "sphere", center: [0, 0, 0.28], radius: 0.08 },
                initial_velocity: [0, 0, -12], start_frame: 1
            }],
            whitewater: { air_shear: { rate: 160, weber: 40, eject: 0.2 } },
            frames: 4, sequence_dir: "spray", playback: "none"
        });
        for (let frame = 1; frame <= 4; frame++) {
            const seek = await ba.fluid.load_sequence_frame({
                sequence_dir: "spray", layer: "spray", frame, object: "Probe"
            });
            if (seek.triangles === 0) continue;
            const object = D.objects.get("Probe");
            const mesh = object.data;
            const counts = {};
            for (const name of ["velocity", "radius", "age", "lifetime", "kind", "slot"]) {
                const attribute = mesh.attributes.get(name);
                counts[name] = attribute ? attribute.data.length : -1;
            }
            const positions = [];
            for (let i = 0; i < 6 && i < mesh.vertices.length; i++) {
                positions.push([
                    mesh.vertices[i].co[0], mesh.vertices[i].co[1], mesh.vertices[i].co[2]
                ]);
            }
            const velocity = [];
            const vector = mesh.attributes.get("velocity").data;
            for (let i = 0; i < 6 && i < vector.length; i++) {
                velocity.push(Array.from(vector[i].vector));
            }
            return {
                frame, seek, counts, positions, velocity,
                vertices: mesh.vertices.length,
                material: object.active_material ? object.active_material.name : null
            };
        }
        return null;
        "#,
    );
    assert!(!result.is_null(), "no solved spray frame");
    assert_eq!(result["seek"]["layer"], "spray");
    let triangles = result["seek"]["triangles"].as_u64().unwrap();
    assert!(triangles > 0 && triangles.is_multiple_of(8), "{result}");
    assert_eq!(
        result["counts"]["velocity"].as_u64().unwrap(),
        result["vertices"].as_u64().unwrap()
    );
    for name in ["velocity", "radius", "age", "lifetime", "kind", "slot"] {
        assert_eq!(
            result["counts"][name].as_u64().unwrap(),
            result["vertices"].as_u64().unwrap(),
            "{name}: {result}"
        );
    }
    let positions = result["positions"].as_array().unwrap();
    if positions.len() == 6 {
        let point = |i: usize| -> [f64; 3] {
            let p = positions[i].as_array().unwrap();
            [p[0].as_f64().unwrap(), p[1].as_f64().unwrap(), p[2].as_f64().unwrap()]
        };
        let distance = |a: [f64; 3], b: [f64; 3]| {
            ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
        };
        let along = distance(point(0), point(1));
        let across = distance(point(2), point(3));
        assert!(along >= across - 1e-6, "{along} < {across}: {result}");
        let speed = result["velocity"]
            .as_array()
            .unwrap()
            .iter()
            .map(|vector| {
                let v = vector.as_array().unwrap();
                (v[0].as_f64().unwrap().powi(2)
                    + v[1].as_f64().unwrap().powi(2)
                    + v[2].as_f64().unwrap().powi(2))
                    .sqrt()
            })
            .fold(0.0f64, f64::max);
        assert!(speed > 0.0, "{result}");
    }
    let material = result["material"].as_str().unwrap_or("");
    assert!(material.starts_with("BA drops p1 · "), "{material}");
}

#[test]
fn rain_json_solves_imports_and_seeks_its_layers() {
    if !gpu_available() {
        return;
    }
    let root = tempfile::tempdir().unwrap();
    let mut session = Session::new();
    let result = session.script(
        root.path(),
        r#"
        const solved = await ba.fluid.solve({
            scenario: "rain", frames: 2, frame_start: 1,
            output_object: "Rain", sequence_dir: "rain-cache",
            rain: {
                preset: "steady_rain", drops: 128, fps: 24,
                rate_mm_hr: 10.0, min_mm: 1.0, max_mm: 2.0,
                wind: [0.0, 1.0], gust: 0.0, shear: 0.0,
                domain_min: [-2.0, -2.0, 0.0], domain_max: [2.0, 2.0, 3.0],
                puddle: {
                    resolution: 32, center: [0.0, 0.0], radius: [0.7, 0.6],
                    preroll_frames: 1, depth_mm: 5.0, shape_noise: 0.1,
                    wet_rim_m: 0.05
                },
                surface_drops: {
                    preset: "glass_rain", origin: [-0.5, 0.5, 0.4],
                    width_m: 0.8, height_m: 0.6, count: 64, sliding: 8,
                    min_mm: 0.5, max_mm: 2.0, subdivisions: 8, preroll_frames: 1
                }
            }
        });
        const imported = await ba.fluid.import_sequence({
            sequence_dir: "rain-cache", output_object: "Imported"
        });
        const puddle = await ba.fluid.load_sequence_frame({
            sequence_dir: "rain-cache", frame: 2, layer: "shallow_water",
            object: "Puddle"
        });
        const glass = await ba.fluid.load_sequence_frame({
            sequence_dir: "rain-cache", frame: 1, layer: "surface_drops",
            object: "Glass"
        });
        const puddleMesh = D.objects.get("Puddle").data;
        const glassMesh = D.objects.get("Glass").data;
        return {
            mode: solved.gpu_fluid.mode,
            playback: solved.gpu_fluid.playback,
            layers: solved.gpu_fluid.layers,
            imported, puddle, glass,
            puddleAttributes: ["thickness", "wet_mask", "height", "foam",
                "velocity", "custom_normal", "rain_rim"].every(
                    name => puddleMesh.attributes.get(name)),
            glassAttributes: ["rain_clear", "rain_path_m", "material_index"].every(
                name => glassMesh.attributes.get(name))
        };
        "#,
    );
    assert_eq!(result["mode"], "rain");
    assert_eq!(result["playback"], "keyed");
    assert_eq!(result["layers"]["rain"]["frames"], 2);
    assert_eq!(result["layers"]["shallow_water"]["frames"], 2);
    assert_eq!(result["layers"]["surface_drops"]["frames"], 2);
    assert_eq!(result["imported"]["frame_start"], 1);
    assert_eq!(result["imported"]["frame_end"], 2);
    assert!(result["imported"]["uploads"].as_u64().unwrap() >= 4, "{result}");
    assert_eq!(result["puddle"]["layer"], "shallow_water");
    assert!(result["puddle"]["vertices"].as_u64().unwrap() > 0);
    assert_eq!(
        result["puddle"]["attributes"],
        json!([
            "custom_normal", "velocity", "height", "foam",
            "thickness", "wet_mask", "rain_rim"
        ])
    );
    assert_eq!(result["puddleAttributes"], true);
    assert_eq!(result["glass"]["layer"], "surface_drops");
    assert!(result["glass"]["triangles"].as_u64().unwrap() > 0);
    assert_eq!(
        result["glass"]["attributes"],
        json!(["custom_normal", "rain_clear", "rain_path_m", "material_index"])
    );
    assert_eq!(result["glassAttributes"], true);
    assert!(root.path().join("rain-cache/rain.json").is_file());
    assert!(root.path().join("rain-cache/rain_0001.bin").is_file());
    assert!(root.path().join("rain-cache/rain_0002.bin").is_file());
}
