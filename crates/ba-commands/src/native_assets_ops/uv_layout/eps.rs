//! EPS writer: export_uv_eps.py, byte for byte.

use super::fmt::py_g;
use super::{Face, Result};
use std::path::Path;

/// export_uv_eps.export: the whole file in one UTF-8 write.
pub fn write(
    path: &Path,
    tile: [i32; 2],
    faces: &[Face],
    different_colors: &[[f64; 3]],
    width: i32,
    height: i32,
    opacity: f64,
) -> Result<()> {
    let mut out = String::new();
    header(&mut out, width, height);
    if opacity > 0.0 {
        // prepare_colors: one PostScript procedure per distinct colour, in set order.
        let mut names: Vec<(String, [f64; 3])> = Vec::with_capacity(different_colors.len());
        for (index, color) in different_colors.iter().enumerate() {
            let name = format!("COLOR_{index}");
            out.push_str(&format!("/{name} {{"));
            out.push_str("gsave\n");
            out.push_str(&format!(
                "{} {} {} setrgbcolor\n",
                py_g(color[0], 3),
                py_g(color[1], 3),
                py_g(color[2], 3)
            ));
            out.push_str("fill\n");
            out.push_str("grestore\n");
            out.push_str("0 setgray\n");
            out.push_str("} def\n");
            names.push((name, *color));
        }
        for face in faces {
            draw_polygon_path(&mut out, tile, &face.uvs, width, height);
            out.push_str("closepath\n");
            let name = names
                .iter()
                .find(|(_, color)| *color == face.color)
                .map(|(name, _)| name.as_str())
                .unwrap_or("COLOR_0");
            out.push_str(&format!("{name}\n"));
        }
    }
    for face in faces {
        draw_polygon_path(&mut out, tile, &face.uvs, width, height);
        out.push_str("closepath\n");
        out.push_str("stroke\n");
    }
    footer(&mut out);
    super::write_atomically(path, |file| {
        std::io::Write::write_all(file, out.as_bytes())
            .map_err(|error| format!("{}: {error}", path.display()))
    })
}

fn header(out: &mut String, width: i32, height: i32) {
    out.push_str("%!PS-Adobe-3.0 EPSF-3.0\n");
    out.push_str(&format!(
        "%%Creator: Blender {}\n",
        ba_bl_ops::BLENDER_VERSION
    ));
    out.push_str("%%Pages: 1\n");
    out.push_str("%%Orientation: Portrait\n");
    out.push_str(&format!("%%BoundingBox: 0 0 {width} {height}\n"));
    out.push_str(&format!(
        "%%HiResBoundingBox: 0.0 0.0 {:.4} {:.4}\n",
        f64::from(width),
        f64::from(height)
    ));
    out.push_str("%%EndComments\n");
    out.push_str("%%Page: 1 1\n");
    out.push_str("0 0 translate\n");
    out.push_str("1.0 1.0 scale\n");
    out.push_str("0 0 0 setrgbcolor\n");
    out.push_str("[] 0 setdash\n");
    out.push_str("1 setlinewidth\n");
    out.push_str("1 setlinejoin\n");
    out.push_str("1 setlinecap\n");
}

fn draw_polygon_path(out: &mut String, tile: [i32; 2], uvs: &[[f64; 2]], width: i32, height: i32) {
    out.push_str("newpath\n");
    for (index, uv) in uvs.iter().enumerate() {
        let x = (uv[0] - f64::from(tile[0])) * f64::from(width);
        let y = (uv[1] - f64::from(tile[1])) * f64::from(height);
        let command = if index == 0 { "moveto" } else { "lineto" };
        out.push_str(&format!(
            "{} {} {command}\n",
            super::fmt::py_fixed(x, 5),
            super::fmt::py_fixed(y, 5)
        ));
    }
}

fn footer(out: &mut String) {
    out.push_str("showpage\n");
    out.push_str("%%EOF\n");
}
