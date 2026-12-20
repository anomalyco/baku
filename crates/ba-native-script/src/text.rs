//! Portable extruded 3D text geometry for the native script facade.
//!
//! The built-in 5x7 outline font is represented as a cell mask. Extracting the
//! filled cell complex yields closed, consistently wound solids whose holes
//! (counters in glyphs such as O, A, B and 8) are real topological handles.

use crate::{Geometry, fallback};
use anyhow::{Context, Result, ensure};
use serde_json::{Map, Value};
use std::collections::{HashMap, hash_map::Entry};

const SIDES: [(usize, usize, i32, i32); 4] =
    [(0, 1, 0, -1), (1, 2, 1, 0), (2, 3, 0, 1), (3, 0, -1, 0)];

#[rustfmt::skip]
fn glyph(ch: char) -> Option<[u8; 7]> {
    Some(match ch {
        ' ' => [0, 0, 0, 0, 0, 0, 0],
        '!' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0, 0b00100],
        '"' => [0b01010, 0b01010, 0, 0, 0, 0, 0],
        '#' => [0b01010, 0b01010, 0b11111, 0b01010, 0b11111, 0b01010, 0b01010],
        '$' => [0b00100, 0b01111, 0b10100, 0b01110, 0b00101, 0b11110, 0b00100],
        '%' => [0b11000, 0b11001, 0b00010, 0b00100, 0b01000, 0b10011, 0b00011],
        '&' => [0b01100, 0b10010, 0b10100, 0b01000, 0b10101, 0b10010, 0b01101],
        '\'' => [0b00100, 0b00100, 0b01000, 0, 0, 0, 0],
        '(' => [0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010],
        ')' => [0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000],
        '*' => [0, 0b00100, 0b10101, 0b01110, 0b10101, 0b00100, 0],
        '+' => [0, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0],
        ',' => [0, 0, 0, 0, 0b01100, 0b00100, 0b01000],
        '-' => [0, 0, 0, 0b11111, 0, 0, 0],
        '.' => [0, 0, 0, 0, 0, 0b01100, 0b01100],
        '/' => [0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000],
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b11111, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b11111],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100],
        ':' => [0, 0b01100, 0b01100, 0, 0b01100, 0b01100, 0],
        ';' => [0, 0b01100, 0b01100, 0, 0b01100, 0b00100, 0b01000],
        '<' => [0b00010, 0b00100, 0b01000, 0b10000, 0b01000, 0b00100, 0b00010],
        '=' => [0, 0, 0b11111, 0, 0b11111, 0, 0],
        '>' => [0b01000, 0b00100, 0b00010, 0b00001, 0b00010, 0b00100, 0b01000],
        '?' => [0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0, 0b00100],
        '@' => [0b01110, 0b10001, 0b10111, 0b10101, 0b10111, 0b10000, 0b01110],
        'A' => [0b11111, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11111, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b11111],
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'D' => [0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01111],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b00010, 0b10010, 0b01100],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001],
        'O' => [0b11111, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11111],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b10101, 0b01010],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        'Y' => [0b10001, 0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100],
        'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        '[' => [0b01110, 0b01000, 0b01000, 0b01000, 0b01000, 0b01000, 0b01110],
        '\\' => [0b10000, 0b01000, 0b01000, 0b00100, 0b00010, 0b00010, 0b00001],
        ']' => [0b01110, 0b00010, 0b00010, 0b00010, 0b00010, 0b00010, 0b01110],
        '^' => [0b00100, 0b01010, 0b10001, 0, 0, 0, 0],
        '_' => [0, 0, 0, 0, 0, 0, 0b11111],
        '`' => [0b01000, 0b00100, 0, 0, 0, 0, 0],
        'a' => [0, 0, 0b01110, 0b00001, 0b01111, 0b10001, 0b01111],
        'b' => [0b10000, 0b10000, 0b10110, 0b11001, 0b10001, 0b10001, 0b11110],
        'c' => [0, 0, 0b01110, 0b10000, 0b10000, 0b10001, 0b01110],
        'd' => [0b00001, 0b00001, 0b01101, 0b10011, 0b10001, 0b10001, 0b01111],
        'e' => [0, 0, 0b01110, 0b10001, 0b11111, 0b10000, 0b01110],
        'f' => [0b00110, 0b01001, 0b01000, 0b11100, 0b01000, 0b01000, 0b01000],
        'g' => [0, 0b01111, 0b10001, 0b10001, 0b01111, 0b00001, 0b01110],
        'h' => [0b10000, 0b10000, 0b10110, 0b11001, 0b10001, 0b10001, 0b10001],
        'i' => [0b00100, 0, 0b01100, 0b00100, 0b00100, 0b00100, 0b01110],
        'j' => [0b00010, 0, 0b00110, 0b00010, 0b00010, 0b10010, 0b01100],
        'k' => [0b10000, 0b10000, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010],
        'l' => [0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'm' => [0, 0, 0b11010, 0b10101, 0b10101, 0b10001, 0b10001],
        'n' => [0, 0, 0b10110, 0b11001, 0b10001, 0b10001, 0b10001],
        'o' => [0, 0, 0b11111, 0b10001, 0b10001, 0b10001, 0b11111],
        'p' => [0, 0, 0b11110, 0b10001, 0b11110, 0b10000, 0b10000],
        'q' => [0, 0, 0b01101, 0b10011, 0b01111, 0b00001, 0b00001],
        'r' => [0, 0, 0b10110, 0b11001, 0b10000, 0b10000, 0b10000],
        's' => [0, 0, 0b01110, 0b10000, 0b01110, 0b00001, 0b11110],
        't' => [0b01000, 0b01000, 0b11100, 0b01000, 0b01000, 0b01001, 0b00110],
        'u' => [0, 0, 0b10001, 0b10001, 0b10001, 0b10011, 0b01101],
        'v' => [0, 0, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'w' => [0, 0, 0b10001, 0b10001, 0b10101, 0b10101, 0b01010],
        'x' => [0, 0, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001],
        'y' => [0, 0, 0b10001, 0b10001, 0b01111, 0b00001, 0b01110],
        'z' => [0, 0, 0b11111, 0b00010, 0b00100, 0b01000, 0b11111],
        '{' => [0b00110, 0b01000, 0b01000, 0b10000, 0b01000, 0b01000, 0b00110],
        '|' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        '}' => [0b01100, 0b00010, 0b00010, 0b00001, 0b00010, 0b00010, 0b01100],
        '~' => [0, 0, 0b01000, 0b10101, 0b00010, 0, 0],
        _ => return None,
    })
}

fn text_string<'a>(p: &'a Map<String, Value>, key: &str, default: &'a str) -> Result<&'a str> {
    match p.get(key) {
        None => Ok(default),
        Some(Value::String(value)) => Ok(value.as_str()),
        Some(_) => Err(fallback(format!("text {key} must be a string"))),
    }
}

fn text_number(p: &Map<String, Value>, key: &str, default: f64) -> Result<f64> {
    match p.get(key) {
        None => Ok(default),
        Some(value) => {
            let number = value
                .as_f64()
                .ok_or_else(|| fallback(format!("text {key} must be a number")))?;
            ensure!(number.is_finite(), "text {key} must be a finite number");
            Ok(number)
        }
    }
}

fn find(parent: &mut [usize], mut node: usize) -> usize {
    while parent[node] != node {
        parent[node] = parent[parent[node]];
        node = parent[node];
    }
    node
}

fn union(parent: &mut [usize], a: usize, b: usize) {
    let a = find(parent, a);
    let b = find(parent, b);
    if a != b {
        parent[b] = a;
    }
}

fn glyph_cells(rows: [u8; 7]) -> Vec<(i32, i32)> {
    let mut cells = [[false; 7]; 5];
    for (row, bits) in rows.iter().enumerate() {
        for (col, column) in cells.iter_mut().enumerate() {
            if bits & (0b10000 >> col) != 0 {
                column[6 - row] = true;
            }
        }
    }
    loop {
        let mut additions = Vec::new();
        for x in 0..4 {
            for y in 0..6 {
                let a = cells[x][y];
                let b = cells[x + 1][y];
                let c = cells[x][y + 1];
                let d = cells[x + 1][y + 1];
                if a && d && !b && !c {
                    additions.push((x, y + 1));
                } else if b && c && !a && !d {
                    additions.push((x + 1, y + 1));
                }
            }
        }
        if additions.is_empty() {
            break;
        }
        for (x, y) in additions {
            cells[x][y] = true;
        }
    }
    let mut out = Vec::new();
    for (x, column) in cells.iter().enumerate() {
        for (y, &filled) in column.iter().enumerate() {
            if filled {
                out.push((x as i32, y as i32));
            }
        }
    }
    out
}

fn corner_node(ix: i32, iy: i32, corner: usize) -> (i32, i32) {
    match corner {
        0 => (ix, iy),
        1 => (ix + 1, iy),
        2 => (ix + 1, iy + 1),
        _ => (ix, iy + 1),
    }
}

fn append_glyph(
    out: &mut Geometry,
    cells: &[(i32, i32)],
    origin_x: f64,
    cell: f64,
    extrude: f32,
) -> Result<()> {
    if cells.is_empty() {
        return Ok(());
    }
    let extruded = extrude > 0.0;
    let mut index = HashMap::with_capacity(cells.len());
    for (i, &pos) in cells.iter().enumerate() {
        index.insert(pos, i);
    }
    let mut parent: Vec<usize> = (0..cells.len() * 4).collect();
    for (i, &(ix, iy)) in cells.iter().enumerate() {
        if let Some(&j) = index.get(&(ix + 1, iy)) {
            union(&mut parent, i * 4 + 1, j * 4);
            union(&mut parent, i * 4 + 2, j * 4 + 3);
        }
        if let Some(&j) = index.get(&(ix, iy + 1)) {
            union(&mut parent, i * 4 + 3, j * 4);
            union(&mut parent, i * 4 + 2, j * 4 + 1);
        }
    }

    let mut vertex_map: HashMap<usize, (u32, u32)> = HashMap::new();
    for (cell_index, &(ix, iy)) in cells.iter().enumerate() {
        let mut front = [0u32; 4];
        let mut back = [0u32; 4];
        for (corner, front_slot) in front.iter_mut().enumerate() {
            let root = find(&mut parent, cell_index * 4 + corner);
            let pair = match vertex_map.entry(root) {
                Entry::Occupied(entry) => *entry.get(),
                Entry::Vacant(entry) => {
                    let (nx, ny) = corner_node(ix, iy, corner);
                    let x = origin_x + f64::from(nx) * cell;
                    let y = f64::from(ny) * cell;
                    let x32 = x as f32;
                    let y32 = y as f32;
                    if !x32.is_finite() || !y32.is_finite() {
                        return Err(fallback("text exceeds mesh precision"));
                    }
                    let front_index = u32::try_from(out.positions.len())
                        .map_err(|_| fallback("text geometry exceeds 32-bit indices"))?;
                    out.positions
                        .push([x32, y32, if extruded { extrude } else { 0.0 }]);
                    let back_index = if extruded {
                        let index = u32::try_from(out.positions.len())
                            .map_err(|_| fallback("text geometry exceeds 32-bit indices"))?;
                        out.positions.push([x32, y32, -extrude]);
                        index
                    } else {
                        front_index
                    };
                    *entry.insert((front_index, back_index))
                }
            };
            *front_slot = pair.0;
            back[corner] = pair.1;
        }
        out.indices.extend([
            [front[0], front[1], front[2]],
            [front[0], front[2], front[3]],
        ]);
        if extruded {
            out.indices
                .extend([[back[0], back[2], back[1]], [back[0], back[3], back[2]]]);
            for (p, q, dx, dy) in SIDES {
                if !index.contains_key(&(ix + dx, iy + dy)) {
                    out.indices
                        .extend([[back[p], back[q], front[q]], [back[p], front[q], front[p]]]);
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn geometry(p: &Value) -> Result<Geometry> {
    let object = p.as_object().context("text expects an options object")?;
    for key in object.keys() {
        if !matches!(
            key.as_str(),
            "body" | "extrude" | "size" | "align_x" | "align_y" | "space_character"
        ) {
            return Err(fallback(format!("unsupported text attribute: {key}")));
        }
    }
    let body = text_string(object, "body", "Text")?;
    let extrude_f64 = text_number(object, "extrude", 0.0)?;
    let size_f64 = text_number(object, "size", 1.0)?;
    let space_character = text_number(object, "space_character", 1.0)?;
    let align_x = match text_string(object, "align_x", "LEFT")?
        .to_ascii_uppercase()
        .as_str()
    {
        "LEFT" => "LEFT",
        "CENTER" => "CENTER",
        "RIGHT" => "RIGHT",
        other => return Err(fallback(format!("unsupported text align_x: {other}"))),
    };
    let align_y = match text_string(object, "align_y", "TOP_BASELINE")?
        .to_ascii_uppercase()
        .as_str()
    {
        "TOP_BASELINE" => "TOP_BASELINE",
        "TOP" => "TOP",
        "CENTER" => "CENTER",
        "BOTTOM_BASELINE" => "BOTTOM_BASELINE",
        "BOTTOM" => "BOTTOM",
        other => return Err(fallback(format!("unsupported text align_y: {other}"))),
    };
    if !size_f64.is_finite() || size_f64 <= 0.0 {
        return Err(fallback("text size must be positive and finite"));
    }
    if !extrude_f64.is_finite() || extrude_f64 < 0.0 {
        return Err(fallback("text extrude must be non-negative and finite"));
    }
    if !space_character.is_finite() || space_character < 0.0 {
        return Err(fallback(
            "text space_character must be non-negative and finite",
        ));
    }
    let size = size_f64 as f32;
    if !size.is_finite() || size <= 0.0 {
        return Err(fallback("text size exceeds mesh precision"));
    }
    let extrude = extrude_f64 as f32;
    if !extrude.is_finite() || (extrude_f64 > 0.0 && extrude == 0.0) {
        return Err(fallback("text extrude exceeds mesh precision"));
    }
    let cell = f64::from(size) / 7.0;
    let advance = 6.0 * space_character * cell;
    let mut out = Geometry::default();
    let mut cursor = 0.0_f64;
    for ch in body.chars() {
        let rows =
            glyph(ch).ok_or_else(|| fallback(format!("unsupported text character: {ch:?}")))?;
        let cells = glyph_cells(rows);
        append_glyph(&mut out, &cells, cursor, cell, extrude)?;
        cursor += advance;
        if !cursor.is_finite() {
            return Err(fallback("text exceeds mesh precision"));
        }
        if out.indices.len() > 2_000_000 {
            return Err(fallback("text geometry is too large"));
        }
    }
    if out.positions.is_empty() {
        return Ok(out);
    }
    let (mut min_x, mut max_x) = (f32::INFINITY, f32::NEG_INFINITY);
    let (mut min_y, mut max_y) = (f32::INFINITY, f32::NEG_INFINITY);
    for position in &out.positions {
        min_x = min_x.min(position[0]);
        max_x = max_x.max(position[0]);
        min_y = min_y.min(position[1]);
        max_y = max_y.max(position[1]);
    }
    let (min_x, max_x, min_y, max_y) = (
        f64::from(min_x),
        f64::from(max_x),
        f64::from(min_y),
        f64::from(max_y),
    );
    let shift_x = match align_x {
        "LEFT" => -min_x,
        "CENTER" => -(min_x + max_x) * 0.5,
        "RIGHT" => -max_x,
        _ => unreachable!(),
    };
    let shift_y = match align_y {
        "TOP_BASELINE" | "BOTTOM_BASELINE" => 0.0,
        "TOP" => -max_y,
        "CENTER" => -(min_y + max_y) * 0.5,
        "BOTTOM" => -min_y,
        _ => unreachable!(),
    };
    for position in &mut out.positions {
        position[0] = (f64::from(position[0]) + shift_x) as f32;
        position[1] = (f64::from(position[1]) + shift_y) as f32;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::{geometry, glyph};
    use crate::topology;
    use serde_json::json;

    fn inspect(p: serde_json::Value) -> serde_json::Value {
        let geometry = geometry(&p).unwrap();
        let object = crate::Object {
            name: "Text".into(),
            transform: crate::Transform::default(),
            geometry,
            material: None,
        };
        topology::inspect(&object).unwrap()
    }

    fn bounds(g: &crate::Geometry) -> ([f32; 3], [f32; 3]) {
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for p in &g.positions {
            for (i, &value) in p.iter().enumerate() {
                min[i] = min[i].min(value);
                max[i] = max[i].max(value);
            }
        }
        (min, max)
    }

    #[test]
    fn extruded_text_is_watertight_and_keeps_glyph_holes() {
        for (body, genus) in [("O", 1), ("A", 1), ("B", 2), ("8", 2)] {
            let report = inspect(json!({"body": body, "extrude": 0.1}));
            assert_eq!(report["watertight"], json!(true), "{body}: {report}");
            assert_eq!(report["genus"], genus, "{body}: {report}");
            assert!(report["triangles"].as_u64().unwrap() > 12);
        }
        let report = inspect(json!({"body": "Hello, 3D!", "extrude": 0.25}));
        assert_eq!(report["watertight"], json!(true), "{report}");
        assert!(report["genus"].as_u64().unwrap() >= 1);
    }

    #[test]
    fn every_ascii_glyph_builds_closed_extruded_surfaces() {
        let body: String = (' '..='~').collect();
        let report = inspect(json!({"body": body, "extrude": 0.1}));
        assert_eq!(report["watertight"], json!(true), "{report}");
        assert!(report["triangles"].as_u64().unwrap() > 1000);
        for ch in ' '..='~' {
            assert!(glyph(ch).is_some(), "missing glyph {ch:?}");
        }
    }

    #[test]
    fn size_extrude_alignment_and_spacing_are_applied() {
        let g = geometry(&json!({"body": "AB", "extrude": 0.25, "size": 1.0})).unwrap();
        let (min, max) = bounds(&g);
        assert!(min[0].abs() < 1e-5);
        assert!((max[1] - 1.0).abs() < 1e-5);
        assert!((min[2] + 0.25).abs() < 1e-5);
        assert!((max[2] - 0.25).abs() < 1e-5);

        let g2 = geometry(&json!({"body": "AB", "extrude": 0.25, "size": 2.0})).unwrap();
        let (_min2, max2) = bounds(&g2);
        assert!((max2[0] - max[0] * 2.0).abs() < 1e-4);
        assert!((max2[1] - max[1] * 2.0).abs() < 1e-4);

        let right = geometry(&json!({"body": "AB", "align_x": "RIGHT"})).unwrap();
        let (_, rmax) = bounds(&right);
        assert!(rmax[0].abs() < 1e-5);
        let center = geometry(&json!({"body": "AB", "align_x": "CENTER"})).unwrap();
        let (cmin, cmax) = bounds(&center);
        assert!((cmin[0] + cmax[0]).abs() < 1e-5);

        let top = geometry(&json!({"body": "AB", "align_y": "TOP"})).unwrap();
        let (_, tmax) = bounds(&top);
        assert!(tmax[1].abs() < 1e-5);
        let bottom = geometry(&json!({"body": "AB", "align_y": "BOTTOM"})).unwrap();
        let (bmin, _) = bounds(&bottom);
        assert!(bmin[1].abs() < 1e-5);
        let vcenter = geometry(&json!({"body": "AB", "align_y": "CENTER"})).unwrap();
        let (vmin, vmax) = bounds(&vcenter);
        assert!((vmin[1] + vmax[1]).abs() < 1e-5);

        let narrow = geometry(&json!({"body": "AB", "space_character": 0.5})).unwrap();
        let wide = geometry(&json!({"body": "AB", "space_character": 2.0})).unwrap();
        let width = |g: &crate::Geometry| {
            let (min, max) = bounds(g);
            max[0] - min[0]
        };
        assert!(width(&wide) > width(&g));
        assert!(width(&g) > width(&narrow));
    }

    #[test]
    fn planar_default_empty_and_unsupported_inputs_fail_closed() {
        let flat = geometry(&json!({"body": "Text"})).unwrap();
        assert!(!flat.positions.is_empty());
        assert!(flat.positions.iter().all(|p| p[2] == 0.0));
        let empty = geometry(&json!({"body": "   "})).unwrap();
        assert!(empty.positions.is_empty() && empty.indices.is_empty());
        for p in [
            json!({"body": "A", "font": "Bfont"}),
            json!({"body": "A", "align_x": "JUSTIFY"}),
            json!({"body": "A", "align_y": "MIDDLE"}),
            json!({"body": "☃"}),
            json!({"body": "A", "size": 0}),
            json!({"body": "A", "extrude": -1}),
            json!({"body": "A", "space_character": -1}),
        ] {
            let err = geometry(&p).unwrap_err();
            assert!(err.to_string().contains("FallbackRequired"), "{p}: {err}");
        }
    }
}
