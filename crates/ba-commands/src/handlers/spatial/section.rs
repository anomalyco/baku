//! Contour endpoints are topological IDs, not quantized coordinates.
//! This keeps narrow walls independent even at large world offsets.
use super::{evaluated, validation, vec3_param};
use crate::CommandContext;
use ba_protocol::CommandError;
use glam::{DVec2, DVec3};
use serde_json::{Value, json};
use std::collections::HashMap;

struct Plane {
    origin: DVec3,
    normal: DVec3,
    u: DVec3,
    v: DVec3,
}

impl Plane {
    fn parse(params: &Value) -> Result<Self, CommandError> {
        let (origin, normal) = if let Some(plane) = params.get("plane") {
            if params.get("axis").is_some() || params.get("value").is_some() {
                return Err(validation("Specify plane or axis/value, not both"));
            }
            let vector = |k| {
                vec3_param(plane, k)?
                    .map(DVec3::from_array)
                    .ok_or_else(|| validation(format!("Missing plane.{k}")))
            };
            let n = vector("normal")?;
            let n = (n / n.abs().max_element())
                .try_normalize()
                .ok_or_else(|| validation("Expected a nonzero plane normal"))?;
            (vector("origin")?, n)
        } else {
            let n = match params["axis"].as_str().unwrap_or("z") {
                "x" => DVec3::X,
                "y" => DVec3::Y,
                "z" => DVec3::Z,
                _ => return Err(validation("Invalid axis")),
            };
            (n * params["value"].as_f64().unwrap_or(0.), n)
        };
        let axis = if normal.x.abs() < 0.9 {
            DVec3::X
        } else {
            DVec3::Y
        };
        let v = normal.cross(axis).normalize();
        Ok(Self {
            origin,
            normal,
            u: v.cross(normal),
            v,
        })
    }

    fn slice(&self, mesh: &evaluated::Geometry) -> Result<Vec<Contour>, CommandError> {
        let d: Vec<_> = mesh
            .points
            .iter()
            .map(|p| {
                let t = (*p - self.origin) * self.normal;
                let sum = t.element_sum();
                if sum.abs() <= 4. * f64::EPSILON * t.abs().element_sum() {
                    0.
                } else {
                    sum
                }
            })
            .collect();
        if d.iter().any(|x| !x.is_finite()) {
            return Err(validation("Plane distance overflow"));
        }
        let mut ids = HashMap::new();
        let mut points = Vec::new();
        let mut edges = Vec::new();
        for &face in &mesh.faces {
            let below = face.map(|i| d[i] < 0.);
            if below[0] == below[1] && below[1] == below[2] {
                continue;
            }
            let mut ends = [0; 2];
            let mut count = 0;
            for k in 0..3 {
                let j = (k + 1) % 3;
                if below[j] == below[k] {
                    continue;
                }
                let (a, b) = if below[k] {
                    (face[k], face[j])
                } else {
                    (face[j], face[k])
                };
                // Collapse all crossings ending exactly at a vertex. A
                // tangent edge then occurs twice and cancels modulo two.
                let key = if d[b] == 0. { (b, b) } else { (a, b) };
                ends[count] = *ids.entry(key).or_insert_with(|| {
                    let p = if a == key.0 {
                        mesh.points[a].lerp(mesh.points[b], d[a] / (d[a] - d[b]))
                    } else {
                        mesh.points[b]
                    };
                    let relative = p - self.origin;
                    points.push(DVec2::new(relative.dot(self.u), relative.dot(self.v)));
                    points.len() - 1
                });
                count += 1;
            }
            if ends[0] != ends[1] {
                ends.sort_unstable();
                edges.push(ends);
            }
        }
        edges.sort_unstable();
        let mut graph = vec![Vec::new(); points.len()];
        for group in edges.chunk_by(|a, b| a == b) {
            if group.len() % 2 == 1 {
                let [a, b] = group[0];
                graph[a].push(b);
                graph[b].push(a);
            }
        }
        split_saddles(&mut points, &mut graph);
        let mut contours = Vec::new();
        let mut position = vec![None; points.len()];
        // Odd endpoints first, then cycles. Split revisited vertices
        // of non-manifold open meshes into independent simple rings.
        for odd in [true, false] {
            for start in 0..graph.len() {
                while !graph[start].is_empty() && (graph[start].len() % 2 == 1) == odd {
                    let mut path = vec![start];
                    position[start] = Some(0);
                    let mut i = start;
                    while let Some(j) = graph[i].pop() {
                        let reverse = graph[j].iter().position(|&v| v == i).unwrap();
                        graph[j].swap_remove(reverse);
                        if let Some(k) = position[j] {
                            let vertices = path[k..].iter().map(|&v| points[v]).collect();
                            contours.push(Contour::new(vertices, true));
                            for v in path.drain(k + 1..) {
                                position[v] = None;
                            }
                        } else {
                            position[j] = Some(path.len());
                            path.push(j);
                        }
                        i = j;
                    }
                    if path.len() > 1 {
                        contours.push(Contour::new(
                            path.iter().map(|&v| points[v]).collect(),
                            false,
                        ));
                    }
                    for v in path {
                        position[v] = None;
                    }
                }
            }
        }
        Ok(contours)
    }
}

// A section can pass exactly through a saddle. Split that vertex into
// degree-two copies, one per filled angular sector, before tracing any
// paths. The ray pointing just above +u determines whether the first
// sector is filled; every incident ray toggles that parity. This is
// independent of the face order and of the orientation of the shell.
fn split_saddles(points: &mut Vec<DVec2>, graph: &mut Vec<Vec<usize>>) {
    for i in 0..graph.len() {
        if graph[i].len() < 4 || !graph[i].len().is_multiple_of(2) {
            continue;
        }
        let p = points[i];
        let mut filled = false;
        // Count crossings strictly beyond p, excluding the incident
        // segments explicitly so roundoff cannot move one across p.
        for (a, neighbours) in graph.iter().enumerate() {
            if a == i {
                continue;
            }
            for &b in neighbours {
                if b > a && b != i && crosses_right(points[a], points[b], p) {
                    filled = !filled;
                }
            }
        }
        let mut rays = std::mem::take(&mut graph[i]);
        let angle = |v: DVec2| {
            let t = v.y.atan2(v.x);
            if t > 0. { t } else { t + std::f64::consts::TAU }
        };
        rays.sort_unstable_by(|&a, &b| {
            let (a, b) = (points[a] - p, points[b] - p);
            angle(a)
                .total_cmp(&angle(b))
                .then_with(|| a.length_squared().total_cmp(&b.length_squared()))
        });
        if filled {
            // The sector straddling +u joins the last and first rays.
            rays.rotate_right(1);
        }
        graph[i].extend_from_slice(&rays[..2]);
        for pair in rays[2..].as_chunks::<2>().0 {
            let copy = points.len();
            for &j in pair {
                let reverse = graph[j].iter_mut().find(|v| **v == i).unwrap();
                *reverse = copy;
            }
            points.push(p);
            graph.push(pair.to_vec());
        }
    }
}

fn crosses_right(a: DVec2, b: DVec2, p: DVec2) -> bool {
    (a.y > p.y) != (b.y > p.y) && p.x < a.x + (p.y - a.y) * (b.x - a.x) / (b.y - a.y)
}

struct Contour {
    vertices: Vec<DVec2>,
    closed: bool,
    area: f64,
    perimeter: f64,
    min: DVec2,
    max: DVec2,
}

impl Contour {
    fn new(vertices: Vec<DVec2>, closed: bool) -> Self {
        let origin = vertices[0];
        let (mut min, mut max) = (origin, origin);
        let mut area = 0.;
        let mut perimeter = 0.;
        for (i, &p) in vertices.iter().enumerate() {
            min = min.min(p);
            max = max.max(p);
            if i > 0 || closed {
                let q = vertices[if i == 0 { vertices.len() - 1 } else { i - 1 }];
                perimeter += p.distance(q);
                area += (q - origin).perp_dot(p - origin);
            }
        }
        Self {
            vertices,
            closed,
            area: if closed { area * 0.5 } else { 0. },
            perimeter,
            min,
            max,
        }
    }

    fn encloses(&self, other: &Self) -> bool {
        if !self.closed
            || self.area.abs() <= other.area.abs()
            || !self.min.cmple(other.min).all()
            || !self.max.cmpge(other.max).all()
        {
            return false;
        }
        let p = (other.vertices[0] + other.vertices[1]) * 0.5;
        let mut inside = false;
        let mut a = *self.vertices.last().unwrap();
        for &b in &self.vertices {
            if crosses_right(a, b, p) {
                inside = !inside;
            }
            a = b;
        }
        inside
    }
}

fn bounds(min: DVec2, max: DVec2) -> [f64; 4] {
    [min.x, min.y, max.x, max.y]
}

pub(super) fn handle(ctx: &mut CommandContext<'_>, params: &Value) -> Result<Value, CommandError> {
    crate::eval::flush(ctx.engine, ctx.state)?;
    let object = params["object"].as_str().unwrap_or_default();
    let plane = Plane::parse(params)?;
    let ([mesh], _) = evaluated::read(ctx, params, [object])?;
    let mut contours = plane.slice(&mesh)?;
    contours.retain(|c| !c.closed || c.area != 0.);
    contours.sort_by(|a, b| b.area.abs().total_cmp(&a.area.abs()));
    let (mut min, mut max) = (DVec2::MAX, DVec2::MIN);
    let (mut area, mut perimeter, mut open) = (0., 0., 0);
    let mut loops = Vec::new();
    for i in 0..contours.len() {
        let (larger, rest) = contours.split_at_mut(i);
        let c = &mut rest[0];
        if !c.perimeter.is_finite() || !c.area.is_finite() {
            return Err(validation("Section coordinates overflow"));
        }
        let kind = if !c.closed {
            open += 1;
            "open"
        } else {
            let hole = larger.iter().filter(|r| r.encloses(c)).count() % 2 == 1;
            if hole != (c.area < 0.) {
                c.vertices.reverse();
                c.area = -c.area;
            }
            area += c.area;
            if hole { "hole" } else { "outer" }
        };
        min = min.min(c.min);
        max = max.max(c.max);
        perimeter += c.perimeter;
        let vertices: Vec<_> = c.vertices.iter().map(|p| p.to_array()).collect();
        loops.push(json!({"kind":kind,"closed":c.closed,"area":c.area,"perimeter":c.perimeter,"bounds_2d":bounds(c.min,c.max),"vertices":vertices}));
    }
    Ok(
        json!({"object":object,"plane":{"origin":plane.origin.to_array(),"normal":plane.normal.to_array(),"u":plane.u.to_array(),"v":plane.v.to_array()},
        "area":area,"perimeter":perimeter,"loops":loops,"open_chains":open,"bounds_2d":(!loops.is_empty()).then(||bounds(min,max))}),
    )
}
