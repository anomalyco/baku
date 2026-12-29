//! Evaluates the scalar and colour part of a material graph at one point.
//!
//! Tests use it to ask what a look actually does with a given surface state
//! instead of how many nodes it has. Textures return a smooth stand-in that
//! depends on their coordinates and scale only, so a pattern that swims shows
//! up as a changed value.

use super::{MaterialGraph, Value};
use crate::H;

/// The surface point being shaded.
#[derive(Clone, Copy)]
pub struct Probe<'a> {
    pub graph: &'a MaterialGraph,
    /// Point attribute by name, without `.cycles.attr.`.
    pub attribute: &'a dyn Fn(&str) -> Option<[f32; 4]>,
    /// Colour ramp bytes (rows of four floats) by content hash.
    pub ramp: &'a dyn Fn(&H) -> Option<Vec<u8>>,
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub view_distance: f32,
    pub ray: Ray,
}

/// What asks for the shading.
#[derive(Clone, Copy, PartialEq)]
pub enum Ray {
    Camera,
    /// A ray towards a light that met this surface after so many metres.
    Shadow(f32),
}

fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn wave(p: [f32; 4], scale: f32, seed: f32) -> f32 {
    let at = |k: [f32; 3]| (scale * (p[0] * k[0] + p[1] * k[1] + p[2] * k[2]) + seed).sin();
    0.5 + 0.11 * (at([1.0, 0.7, 0.4]) + at([-0.6, 1.1, 0.8]) + at([0.3, -0.9, 1.3]))
}

impl Probe<'_> {
    /// Value arriving at `inlet`, or `None` when nothing sets it.
    pub fn input(&self, node: u32, inlet: &str) -> Option<[f32; 4]> {
        let link = |l: &&super::Link| l.dst == node && l.inlet == inlet;
        if let Some(l) = self.graph.links.iter().find(link) {
            return Some(self.output(l.src, l.out));
        }
        match self.graph.nodes.get(&node)?.params.get(inlet)? {
            Value::F32(v) => Some([*v; 4]),
            Value::F3([x, y, z]) => Some([*x, *y, *z, 1.0]),
            _ => None,
        }
    }

    pub fn output(&self, id: u32, out: &str) -> [f32; 4] {
        let node = &self.graph.nodes[&id];
        let get = |name: &str, default: f32| self.input(id, name).unwrap_or([default; 4]);
        let num = |name: &str, default: f32| get(name, default)[0];
        let op = |name: &str| match node.params.get(name) {
            Some(Value::Enum(op)) => op.as_str(),
            _ => "",
        };
        let flag = |name: &str| node.params.get(name) == Some(&Value::Bool(true));
        let all = |f: &dyn Fn(usize) -> f32| std::array::from_fn(f);
        match node.ty {
            "attribute" => {
                let Some(Value::Str(name)) = node.params.get("attribute") else {
                    panic!("attribute node {id} has no name");
                };
                let name = name.strip_prefix(".cycles.attr.").unwrap_or(name);
                let v = (self.attribute)(name).unwrap_or_else(|| {
                    let m = get("missing", 0.0);
                    [m[0], m[1], m[2], num("missing_alpha", 0.0)]
                });
                match out {
                    "alpha" => [v[3]; 4],
                    "fac" => [(v[0] + v[1] + v[2]) / 3.0; 4],
                    _ => v,
                }
            }
            "geometry" => {
                let [x, y, z] = if out == "position" { self.position } else { self.normal };
                [x, y, z, 1.0]
            }
            "texture_coordinate" => [self.position[0], self.position[1], self.position[2], 1.0],
            "camera_info" => [self.view_distance; 4],
            "light_path" => {
                let v = match (out, self.ray) {
                    ("is_camera_ray", Ray::Camera) | ("is_shadow_ray", Ray::Shadow(_)) => 1.0,
                    ("ray_length", Ray::Shadow(length)) => length,
                    _ => 0.0,
                };
                [v; 4]
            }
            "value" => get("value", 0.0),
            "separate_color" | "separate_xyz" => {
                let v = self
                    .input(id, "color")
                    .or_else(|| self.input(id, "vector"))
                    .unwrap_or_default();
                [v[match out {
                    "r" | "x" => 0,
                    "g" | "y" => 1,
                    _ => 2,
                }]; 4]
            }
            "map_range" => {
                let [a, b] = [num("from_min", 0.0), num("from_max", 1.0)];
                let t = (num("value", 1.0) - a) / (b - a);
                let clamp = node.params.get("clamp") != Some(&Value::Bool(false));
                let t = if clamp { t.clamp(0.0, 1.0) } else { t };
                [mix(num("to_min", 0.0), num("to_max", 1.0), t); 4]
            }
            "math" => {
                let (a, b) = (num("value1", 0.5), num("value2", 0.5));
                let v = match op("math_type") {
                    "add" | "" => a + b,
                    "subtract" => a - b,
                    "multiply" => a * b,
                    "divide" => a / b,
                    "maximum" => a.max(b),
                    "minimum" => a.min(b),
                    "greater_than" => f32::from(u8::from(a > b)),
                    "less_than" => f32::from(u8::from(a < b)),
                    "power" => a.powf(b),
                    other => panic!("probe has no math {other}"),
                };
                [if flag("use_clamp") { v.clamp(0.0, 1.0) } else { v }; 4]
            }
            "vector_math" => {
                let (a, b) = (get("vector1", 0.0), get("vector2", 0.0));
                let length = |v: [f32; 4]| v[..3].iter().map(|x| x * x).sum::<f32>().sqrt();
                match op("math_type") {
                    "add" | "" => all(&|i| a[i] + b[i]),
                    "subtract" => all(&|i| a[i] - b[i]),
                    "multiply" => all(&|i| a[i] * b[i]),
                    "scale" => all(&|i| a[i] * num("scale", 1.0)),
                    "length" => [length(a); 4],
                    "normalize" => all(&|i| a[i] / length(a).max(1e-20)),
                    other => panic!("probe has no vector math {other}"),
                }
            }
            "mix" | "mix_color" => {
                let [a, b, kind] = if node.ty == "mix" {
                    ["color1", "color2", "mix_type"]
                } else {
                    ["a", "b", "blend_type"]
                };
                let (a, b, t) = (get(a, 0.0), get(b, 0.0), num("fac", 0.5).clamp(0.0, 1.0));
                match op(kind) {
                    "mix" | "" => all(&|i| mix(a[i], b[i], t)),
                    "multiply" => all(&|i| mix(a[i], a[i] * b[i], t)),
                    other => panic!("probe has no blend {other}"),
                }
            }
            "rgb_ramp" => {
                let t = num("fac", 0.5).clamp(0.0, 1.0);
                let Some(Value::Array(hash)) = node.params.get("color_ramp") else {
                    panic!("ramp {id} has no table");
                };
                let table = (self.ramp)(hash).expect("ramp table");
                let (rows, _) = table.as_chunks::<16>();
                let value = |row: usize, k: usize| {
                    f32::from_le_bytes(std::array::from_fn(|b| rows[row][4 * k + b]))
                };
                let at = t * (rows.len() - 1) as f32;
                let i = (at as usize).min(rows.len() - 2);
                all(&|k| mix(value(i, k), value(i + 1, k), at - i as f32))
            }
            "noise_texture" | "voronoi_texture" => {
                let p = get("vector", 0.0);
                let scale = num("scale", 1.0);
                match out {
                    "color" => all(&|k| wave(p, scale, 1.7 * k as f32)),
                    _ => [wave(p, scale, 0.0); 4],
                }
            }
            "bump" => {
                let n = self.input(id, "normal").unwrap_or([
                    self.normal[0],
                    self.normal[1],
                    self.normal[2],
                    1.0,
                ]);
                let h = num("strength", 1.0) * num("distance", 1.0) * num("height", 1.0);
                all(&|k| n[k] + h)
            }
            other => panic!("probe cannot evaluate {other}"),
        }
    }
}