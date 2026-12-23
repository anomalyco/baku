//! STL, binary and ASCII. Triangles in the file's own Z-up frame; a facet's
//! stored normal becomes the normal of its three corners.
use super::model::{Mesh, Model};
use glam::Vec3;
use std::collections::HashMap;

/// Binary STL of every mesh in world space. Polygons are fanned.
pub fn write(model: &Model) -> Result<Vec<u8>, String> {
    let count = u32::try_from(model.triangle_count())
        .map_err(|_| "an STL file holds at most 4294967295 triangles".to_string())?;
    let mut out = Vec::with_capacity(84 + count as usize * 50);
    let mut header = [0u8; 80];
    header[..15].copy_from_slice(b"Baku binary STL");
    out.extend_from_slice(&header);
    out.extend_from_slice(&count.to_le_bytes());
    for source in &model.meshes {
        let mut mesh = source.clone();
        mesh.bake();
        for face in mesh.faces() {
            let ring = &mesh.corners[face];
            for i in 1..ring.len().saturating_sub(1) {
                let [a, b, c] = [ring[0], ring[i], ring[i + 1]]
                    .map(|v| Vec3::from_array(mesh.positions[v as usize]));
                let normal = (b - a).cross(c - a).normalize_or_zero();
                for v in [normal, a, b, c] {
                    for value in v.to_array() {
                        out.extend_from_slice(&value.to_le_bytes());
                    }
                }
                out.extend_from_slice(&[0, 0]);
            }
        }
    }
    Ok(out)
}

/// ASCII STL of every mesh in world space. Polygons are fanned.
pub fn write_ascii(model: &Model, solid_name: &str) -> Result<Vec<u8>, String> {
    use std::fmt::Write as _;
    let clean = solid_name
        .chars()
        .map(|c| if c.is_control() { '_' } else { c })
        .collect::<String>();
    let name = if clean.trim().is_empty() {
        "Baku".to_owned()
    } else {
        clean.trim().to_owned()
    };
    let mut out = format!("solid {name}\n");
    for source in &model.meshes {
        let mut mesh = source.clone();
        mesh.bake();
        for face in mesh.faces() {
            let ring = &mesh.corners[face];
            for i in 1..ring.len().saturating_sub(1) {
                let [a, b, c] = [ring[0], ring[i], ring[i + 1]]
                    .map(|v| Vec3::from_array(mesh.positions[v as usize]));
                let n = (b - a).cross(c - a).normalize_or_zero();
                let _ = writeln!(out, "  facet normal {:e} {:e} {:e}", n.x, n.y, n.z);
                out.push_str("    outer loop\n");
                for v in [a, b, c] {
                    let _ = writeln!(out, "      vertex {:e} {:e} {:e}", v.x, v.y, v.z);
                }
                out.push_str("    endloop\n  endfacet\n");
            }
        }
    }
    let _ = writeln!(out, "endsolid {name}");
    Ok(out.into_bytes())
}

struct Soup {
    mesh: Mesh,
    seen: HashMap<[u32; 3], u32>,
}

impl Soup {
    fn new(name: &str) -> Self {
        Self {
            mesh: Mesh::named(name),
            seen: HashMap::new(),
        }
    }

    fn triangle(&mut self, normal: [f32; 3], corners: [[f32; 3]; 3]) {
        let ring = corners.map(|p| {
            let key = p.map(|v| if v == 0. { 0 } else { v.to_bits() });
            let next = self.mesh.positions.len() as u32;
            *self.seen.entry(key).or_insert_with(|| {
                self.mesh.positions.push(p);
                next
            })
        });
        let [a, b, c] = corners.map(Vec3::from_array);
        // In doubles, so a long stored normal does not overflow its own length.
        let stored = Vec3::from_array(normal).as_dvec3();
        let normal = match stored.try_normalize() {
            Some(unit) if stored.is_finite() && stored.length() > 1e-6 => unit.as_vec3(),
            _ => (b - a).cross(c - a).normalize_or_zero(),
        };
        self.mesh.push_face(&ring);
        self.mesh.normals.extend([normal.to_array(); 3]);
    }
}

fn binary(bytes: &[u8], name: &str) -> Result<Model, String> {
    let count = u32::from_le_bytes(bytes[80..84].try_into().unwrap()) as usize;
    let body = &bytes[84..];
    if body.len() / 50 < count {
        return Err(format!(
            "the STL header declares {count} triangles but the file holds {}",
            body.len() / 50
        ));
    }
    let mut soup = Soup::new(name);
    for record in body.as_chunks::<50>().0.iter().take(count) {
        let mut values = [0f32; 12];
        for (value, chunk) in values.iter_mut().zip(record.as_chunks::<4>().0) {
            *value = f32::from_le_bytes(*chunk);
        }
        let v = |i: usize| [values[i], values[i + 1], values[i + 2]];
        soup.triangle(v(0), [v(3), v(6), v(9)]);
    }
    Ok(Model {
        meshes: vec![soup.mesh],
        ..Default::default()
    })
}

fn ascii(text: &str, name: &str) -> Result<Model, String> {
    let mut model = Model::default();
    let mut soup = Soup::new(name);
    let mut normal = [0.0; 3];
    let mut ring: Vec<[f32; 3]> = Vec::new();
    let triple = |fields: &[&str], line: usize| -> Result<[f32; 3], String> {
        let mut out = [0.0; 3];
        if fields.len() < 3 {
            return Err(format!("STL line {line}: expected three numbers"));
        }
        for (slot, field) in out.iter_mut().zip(fields) {
            *slot = field
                .parse()
                .map_err(|_| format!("STL line {line}: '{field}' is not a number"))?;
        }
        Ok(out)
    };
    for (number, line) in text.lines().enumerate() {
        let number = number + 1;
        // Keywords are written in either case.
        let lower = line.to_ascii_lowercase();
        let keys: Vec<&str> = lower.split_whitespace().collect();
        let fields: Vec<&str> = line.split_whitespace().collect();
        match (keys.as_slice(), fields.as_slice()) {
            (["solid", ..], [_, rest @ ..]) => {
                if soup.mesh.face_count() > 0 {
                    model
                        .meshes
                        .push(std::mem::replace(&mut soup, Soup::new(name)).mesh);
                }
                soup.mesh.name = if rest.is_empty() {
                    name.to_owned()
                } else {
                    rest.join(" ")
                };
            }
            (["facet", "normal", ..], [_, _, rest @ ..]) => normal = triple(rest, number)?,
            (["vertex", ..], [_, rest @ ..]) => ring.push(triple(rest, number)?),
            (["endloop", ..], _) => {
                // A loop of more than three vertices is fanned, as its facet is planar.
                for i in 1..ring.len().saturating_sub(1) {
                    soup.triangle(normal, [ring[0], ring[i], ring[i + 1]]);
                }
                ring.clear();
            }
            _ => {}
        }
    }
    if soup.mesh.face_count() > 0 {
        model.meshes.push(soup.mesh);
    }
    Ok(model)
}

/// Read a binary or ASCII STL; one mesh per solid, vertices welded by position.
pub fn read(bytes: &[u8], name: &str) -> Result<Model, String> {
    // A binary file may begin with "solid" too: its length decides.
    let binary_len = (bytes.len() >= 84)
        .then(|| 84 + u64::from(u32::from_le_bytes(bytes[80..84].try_into().unwrap())) * 50);
    let text = bytes
        .trim_ascii_start()
        .get(..5)
        .is_some_and(|head| head.eq_ignore_ascii_case(b"solid"))
        && !bytes.contains(&0);
    let mut model = if binary_len == Some(bytes.len() as u64) || !text {
        if bytes.len() < 84 {
            return Err("the STL file is shorter than its 84-byte header".into());
        }
        binary(bytes, name)?
    } else {
        ascii(&String::from_utf8_lossy(bytes), name)?
    };
    if model.meshes.iter().all(|mesh| mesh.face_count() == 0) {
        return Err("the STL file has no triangles".into());
    }
    model.sanitize()?;
    model.meshes.retain(|mesh| mesh.face_count() > 0);
    if model.meshes.is_empty() {
        return Err("the STL file has only degenerate triangles".into());
    }
    Ok(model)
}
