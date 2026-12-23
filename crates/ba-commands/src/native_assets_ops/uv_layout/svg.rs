//! SVG writer: export_uv_svg.py, byte for byte.

use super::fmt::{escape_xml, py_fixed, py_g, py_round};
use super::{Face, Result};
use std::path::Path;

/// export_uv_svg.export: the whole file in one UTF-8 write.
pub fn write(
    path: &Path,
    tile: [i32; 2],
    faces: &[Face],
    width: i32,
    height: i32,
    opacity: f64,
    blend_filepath: &str,
) -> Result<()> {
    let mut out = String::new();
    header(&mut out, width, height, blend_filepath)?;
    draw_polygons(&mut out, tile, faces, width, height, opacity);
    footer(&mut out);
    super::write_atomically(path, |file| {
        std::io::Write::write_all(file, out.as_bytes())
            .map_err(|error| format!("{}: {error}", path.display()))
    })
}

fn header(out: &mut String, width: i32, height: i32, blend_filepath: &str) -> Result<()> {
    out.push_str("<?xml version=\"1.0\" standalone=\"no\"?>\n");
    out.push_str("<!DOCTYPE svg PUBLIC \"-//W3C//DTD SVG 1.1//EN\" \n");
    out.push_str("  \"http://www.w3.org/Graphics/SVG/1.1/DTD/svg11.dtd\">\n");
    out.push_str(&format!(
        "<svg width=\"{width}\" height=\"{height}\" viewBox=\"0 0 {width} {height}\"\n"
    ));
    out.push_str("     xmlns=\"http://www.w3.org/2000/svg\" version=\"1.1\">\n");
    // "{basename(bpy.data.filepath)}, (Blender {bpy.app.version_string})"
    let name = Path::new(blend_filepath)
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    let desc = format!("{name}, (Blender {})", ba_bl_ops::BLENDER_VERSION);
    out.push_str(&format!("<desc>{}</desc>\n", escape_xml(&desc)));
    Ok(())
}

fn draw_polygons(
    out: &mut String,
    tile: [i32; 2],
    faces: &[Face],
    width: i32,
    height: i32,
    opacity: f64,
) {
    let opacity = py_g(opacity, 2);
    for face in faces {
        out.push_str("<polygon stroke=\"black\" stroke-width=\"1\"");
        out.push_str(&format!(
            " fill=\"{}\" fill-opacity=\"{opacity}\"",
            color_string(&face.color)
        ));
        out.push_str(" points=\"");
        for uv in &face.uvs {
            let x = uv[0] - f64::from(tile[0]);
            let y = 1.0 - uv[1] + f64::from(tile[1]);
            out.push_str(&format!(
                "{},{} ",
                py_fixed(x * f64::from(width), 3),
                py_fixed(y * f64::from(height), 3)
            ));
        }
        out.push_str("\" />\n");
    }
}

/// get_color_string: "rgb({round(r*255)}, {round(g*255)}, {round(b*255)})".
fn color_string(color: &[f64; 3]) -> String {
    format!(
        "rgb({}, {}, {})",
        py_round(color[0] * 255.0),
        py_round(color[1] * 255.0),
        py_round(color[2] * 255.0)
    )
}

fn footer(out: &mut String) {
    out.push_str("\n</svg>\n");
}
