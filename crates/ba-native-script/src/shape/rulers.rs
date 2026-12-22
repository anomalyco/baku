//! Crisp 3D vector-stroke orthographic coordinate rulers and grid overlays for visual agent feedback.
//! Tagged `studioRig: true` with camera-ray-only unlit shaders so they cast zero shadows, never
//! pollute GI lighting, and are excluded from `qa()` and `export.glb` / model bounds.

use crate::Geometry;
use anyhow::{Context, Result, ensure};
use glam::Vec3;
use serde_json::Value;

/// Push an oriented 3D rectangular bar from `p0` to `p1` in the `(u, v, n)` frame with half-thickness `r`.
fn push_bar(g: &mut Geometry, p0: Vec3, p1: Vec3, n: Vec3, half_w: f32, half_d: f32) {
    let dir = p1 - p0;
    let len = dir.length();
    if len <= 1e-7 {
        return;
    }
    let t = dir / len;
    let perp = n.cross(t).normalize_or_zero();
    let w = perp * half_w;
    let d = n * half_d;
    let e = t * (half_w * 0.35);
    let a = p0 - e;
    let b = p1 + e;

    let base = g.positions.len() as u32;
    let verts = [
        a - w - d,
        b - w - d,
        b + w - d,
        a + w - d,
        a - w + d,
        b - w + d,
        b + w + d,
        a + w + d,
    ];
    for v in verts {
        g.positions.push(v.to_array());
    }
    g.indices.extend([
        [base, base + 2, base + 1],
        [base, base + 3, base + 2],
        [base + 4, base + 5, base + 6],
        [base + 4, base + 6, base + 7],
        [base, base + 1, base + 5],
        [base, base + 5, base + 4],
        [base + 1, base + 2, base + 6],
        [base + 1, base + 6, base + 5],
        [base + 2, base + 3, base + 7],
        [base + 2, base + 7, base + 6],
        [base + 3, base, base + 4],
        [base + 3, base + 4, base + 7],
    ]);
}

/// Normalized glyph strokes `[x0, y0, x1, y1]` in `[0..1] x [0..1]`.
fn glyph_strokes(ch: char) -> &'static [[f32; 4]] {
    match ch {
        '0' => &[
            [0.1, 0.05, 0.9, 0.05],
            [0.9, 0.05, 0.9, 0.95],
            [0.9, 0.95, 0.1, 0.95],
            [0.1, 0.95, 0.1, 0.05],
        ],
        '1' => &[[0.55, 0.05, 0.55, 0.95], [0.3, 0.78, 0.55, 0.95], [0.25, 0.05, 0.8, 0.05]],
        '2' => &[
            [0.1, 0.95, 0.9, 0.95],
            [0.9, 0.95, 0.9, 0.52],
            [0.9, 0.52, 0.1, 0.52],
            [0.1, 0.52, 0.1, 0.05],
            [0.1, 0.05, 0.9, 0.05],
        ],
        '3' => &[
            [0.1, 0.95, 0.9, 0.95],
            [0.9, 0.95, 0.9, 0.05],
            [0.1, 0.05, 0.9, 0.05],
            [0.2, 0.52, 0.9, 0.52],
        ],
        '4' => &[
            [0.1, 0.95, 0.1, 0.48],
            [0.1, 0.48, 0.9, 0.48],
            [0.82, 0.95, 0.82, 0.05],
        ],
        '5' => &[
            [0.9, 0.95, 0.1, 0.95],
            [0.1, 0.95, 0.1, 0.52],
            [0.1, 0.52, 0.9, 0.52],
            [0.9, 0.52, 0.9, 0.05],
            [0.9, 0.05, 0.1, 0.05],
        ],
        '6' => &[
            [0.9, 0.95, 0.1, 0.95],
            [0.1, 0.95, 0.1, 0.05],
            [0.1, 0.05, 0.9, 0.05],
            [0.9, 0.05, 0.9, 0.52],
            [0.9, 0.52, 0.1, 0.52],
        ],
        '7' => &[[0.1, 0.95, 0.9, 0.95], [0.9, 0.95, 0.4, 0.05]],
        '8' => &[
            [0.1, 0.05, 0.9, 0.05],
            [0.9, 0.05, 0.9, 0.95],
            [0.9, 0.95, 0.1, 0.95],
            [0.1, 0.95, 0.1, 0.05],
            [0.1, 0.52, 0.9, 0.52],
        ],
        '9' => &[
            [0.1, 0.05, 0.9, 0.05],
            [0.9, 0.05, 0.9, 0.95],
            [0.9, 0.95, 0.1, 0.95],
            [0.1, 0.95, 0.1, 0.48],
            [0.1, 0.48, 0.9, 0.48],
        ],
        '-' => &[[0.15, 0.5, 0.85, 0.5]],
        '+' => &[[0.15, 0.5, 0.85, 0.5], [0.5, 0.2, 0.5, 0.8]],
        '.' => &[
            [0.42, 0.05, 0.58, 0.05],
            [0.58, 0.05, 0.58, 0.18],
            [0.42, 0.18, 0.58, 0.18],
            [0.42, 0.05, 0.42, 0.18],
        ],
        'X' => &[[0.1, 0.05, 0.9, 0.95], [0.1, 0.95, 0.9, 0.05]],
        'Y' => &[[0.1, 0.95, 0.5, 0.48], [0.9, 0.95, 0.5, 0.48], [0.5, 0.48, 0.5, 0.05]],
        'Z' => &[[0.1, 0.95, 0.9, 0.95], [0.9, 0.95, 0.1, 0.05], [0.1, 0.05, 0.9, 0.05]],
        'F' => &[[0.15, 0.05, 0.15, 0.95], [0.15, 0.95, 0.85, 0.95], [0.15, 0.52, 0.72, 0.52]],
        'R' => &[
            [0.15, 0.05, 0.15, 0.95],
            [0.15, 0.95, 0.85, 0.95],
            [0.85, 0.95, 0.85, 0.52],
            [0.85, 0.52, 0.15, 0.52],
            [0.45, 0.52, 0.88, 0.05],
        ],
        'T' => &[[0.1, 0.95, 0.9, 0.95], [0.5, 0.05, 0.5, 0.95]],
        'B' => &[
            [0.15, 0.05, 0.15, 0.95],
            [0.15, 0.95, 0.82, 0.95],
            [0.82, 0.95, 0.82, 0.05],
            [0.82, 0.05, 0.15, 0.05],
            [0.15, 0.52, 0.82, 0.52],
        ],
        'K' => &[[0.15, 0.05, 0.15, 0.95], [0.85, 0.95, 0.15, 0.5], [0.15, 0.5, 0.85, 0.05]],
        'm' => &[
            [0.1, 0.05, 0.1, 0.65],
            [0.1, 0.65, 0.9, 0.65],
            [0.5, 0.05, 0.5, 0.65],
            [0.9, 0.05, 0.9, 0.65],
        ],
        'c' => &[[0.85, 0.65, 0.15, 0.65], [0.15, 0.65, 0.15, 0.05], [0.15, 0.05, 0.85, 0.05]],
        _ => &[],
    }
}

fn push_text(
    g: &mut Geometry,
    text: &str,
    center: Vec3,
    u_right: Vec3,
    v_up: Vec3,
    n_cam: Vec3,
    char_h: f32,
) {
    let char_w = char_h * 0.60;
    let adv = char_h * 0.76;
    let stroke_r = (char_h * 0.078).max(1e-5);
    let total_w = (text.chars().count() as f32 - 1.0).max(0.0) * adv + char_w;
    let start = center - u_right * (total_w * 0.5) - v_up * (char_h * 0.5);

    for (idx, ch) in text.chars().enumerate() {
        let base = start + u_right * (idx as f32 * adv);
        for &[x0, y0, x1, y1] in glyph_strokes(ch) {
            let p0 = base + u_right * (x0 * char_w) + v_up * (y0 * char_h);
            let p1 = base + u_right * (x1 * char_w) + v_up * (y1 * char_h);
            push_bar(g, p0, p1, n_cam, stroke_r, stroke_r * 0.5);
        }
    }
}

fn choose_steps(max_span: f32) -> (f32, f32, usize) {
    if max_span <= 0.16 {
        (0.02, 0.005, 2)
    } else if max_span <= 0.45 {
        (0.05, 0.01, 2)
    } else if max_span <= 1.15 {
        (0.10, 0.02, 2)
    } else if max_span <= 2.80 {
        (0.25, 0.05, 2)
    } else {
        (0.50, 0.10, 1)
    }
}

fn format_coord(val: f32, decimals: usize) -> String {
    if val.abs() < 1e-5 {
        return "0".to_owned();
    }
    let s = format!("{val:.decimals$}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    // Compact leading "0." -> "." when space is tight? Keep "0.05" / "-0.1" for unambiguous meter reading!
    if trimmed.is_empty() || trimmed == "-0" {
        "0".to_owned()
    } else {
        trimmed.to_owned()
    }
}

/// Build `(axes_and_labels, grid_hairlines)` for the requested orthographic view (`"front"|"side"|"back"|"left"|"top"`).
pub(super) fn build_ortho_rulers(opts: &Value) -> Result<(Geometry, Geometry)> {
    let min_v = super::point(&opts["min"], "ruler.min")?;
    let max_v = super::point(&opts["max"], "ruler.max")?;
    let view = opts["view"].as_str().unwrap_or("front");
    let span = (max_v - min_v).max(Vec3::splat(1e-3));
    let max_span = span.max_element();
    ensure!(max_span.is_finite() && max_span > 0.0, "invalid ruler bounds");

    let (major, minor, decimals) = choose_steps(max_span);
    let line_r = (max_span * 0.0019).max(1e-5);
    let grid_r = (max_span * 0.00085).max(1e-5);
    let char_h = (max_span * 0.026).max(1e-4);
    let pad = max_span * 0.045;

    // Frame: (u_right, v_up, n_cam, h_lo, h_hi, v_lo, v_hi, depth_front, h_label, v_label)
    let (u_right, v_up, n_cam, h_min, h_max, v_min, v_max, depth_front, h_title, v_title) = match view {
        "side" | "right" => (
            Vec3::Y,
            Vec3::Z,
            Vec3::X,
            min_v.y,
            max_v.y,
            min_v.z,
            max_v.z,
            max_v.x + max_span * 0.015,
            "-Y:FRT  Y(m)",
            "Z(m)",
        ),
        "left" => (
            Vec3::NEG_Y,
            Vec3::Z,
            Vec3::NEG_X,
            -max_v.y,
            -min_v.y,
            min_v.z,
            max_v.z,
            min_v.x - max_span * 0.015,
            "Y(m)",
            "Z(m)",
        ),
        "back" => (
            Vec3::NEG_X,
            Vec3::Z,
            Vec3::Y,
            -max_v.x,
            -min_v.x,
            min_v.z,
            max_v.z,
            max_v.y + max_span * 0.015,
            "X(m)",
            "Z(m)",
        ),
        "top" => (
            Vec3::X,
            Vec3::Y,
            Vec3::Z,
            min_v.x,
            max_v.x,
            min_v.y,
            max_v.y,
            max_v.z + max_span * 0.015,
            "X(m)",
            "Y(m)",
        ),
        _ => (
            // "front": camera at -Y looking +Y, screen right = +X, screen up = +Z
            Vec3::X,
            Vec3::Z,
            Vec3::NEG_Y,
            min_v.x,
            max_v.x,
            min_v.z,
            max_v.z,
            min_v.y - max_span * 0.015,
            "X(m)",
            "Z(m)",
        ),
    };

    let h0 = ((h_min / major).floor() * major) - major * 0.0;
    let h1 = (h_max / major).ceil() * major;
    let v0 = (v_min / major).floor() * major;
    let v1 = (v_max / major).ceil() * major;

    // Place horizontal X/Y ruler along the TOP edge so ground planes at z=0 never occlude it!
    let axis_h_v = v1 + pad * 0.55;
    let axis_v_h = h0 - pad * 0.65;
    let plane_o = n_cam * depth_front;

    let mut axes = Geometry::default();
    let mut grid = Geometry::default();

    // Main horizontal (top) & vertical (left) ruler spines
    push_bar(
        &mut axes,
        plane_o + u_right * axis_v_h + v_up * axis_h_v,
        plane_o + u_right * (h1 + pad * 0.35) + v_up * axis_h_v,
        n_cam,
        line_r,
        line_r * 0.5,
    );
    push_bar(
        &mut axes,
        plane_o + u_right * axis_v_h + v_up * v0,
        plane_o + u_right * axis_v_h + v_up * axis_h_v,
        n_cam,
        line_r,
        line_r * 0.5,
    );

    // Horizontal ticks (pointing UP above top spine), labels & vertical grid lines
    let n_minor_h = (((h1 - h0) / minor).round() as i32).clamp(1, 400);
    let major_ratio = (major / minor).round().max(1.0) as i32;
    let base_idx_h = (h0 / minor).round() as i32;
    for step in 0..=n_minor_h {
        let idx = base_idx_h + step;
        let h_val = idx as f32 * minor;
        let is_maj = idx.rem_euclid(major_ratio) == 0;
        let tick_len = if is_maj { max_span * 0.018 } else { max_span * 0.009 };
        let p_bot = plane_o + u_right * h_val + v_up * axis_h_v;
        let p_top = p_bot + v_up * tick_len;
        push_bar(&mut axes, p_bot, p_top, n_cam, if is_maj { line_r } else { line_r * 0.7 }, line_r * 0.4);

        if is_maj {
            let world_val = if matches!(view, "left" | "back") { -h_val } else { h_val };
            let lbl = format_coord(world_val, decimals);
            let lbl_pos = p_top + v_up * (char_h * 0.72);
            push_text(&mut axes, &lbl, lbl_pos, u_right, v_up, n_cam, char_h * 0.88);

            // Grid hairline across the subject box
            push_bar(
                &mut grid,
                plane_o + u_right * h_val + v_up * v0,
                plane_o + u_right * h_val + v_up * v1,
                n_cam,
                grid_r,
                grid_r * 0.4,
            );
        }
    }

    // Vertical ticks, labels & horizontal grid lines
    let n_minor_v = (((v1 - v0) / minor).round() as i32).clamp(1, 400);
    let base_idx_v = (v0 / minor).round() as i32;
    for step in 0..=n_minor_v {
        let idx = base_idx_v + step;
        let v_val = idx as f32 * minor;
        let is_maj = idx.rem_euclid(major_ratio) == 0;
        let tick_len = if is_maj { max_span * 0.020 } else { max_span * 0.010 };
        let p_right = plane_o + u_right * axis_v_h + v_up * v_val;
        let p_left = p_right - u_right * tick_len;
        push_bar(&mut axes, p_right, p_left, n_cam, if is_maj { line_r } else { line_r * 0.7 }, line_r * 0.4);

        if is_maj {
            let lbl = format_coord(v_val, decimals);
            let lbl_w = lbl.len() as f32 * char_h * 0.42 + char_h * 0.35;
            let lbl_pos = p_left - u_right * lbl_w;
            push_text(&mut axes, &lbl, lbl_pos, u_right, v_up, n_cam, char_h);

            push_bar(
                &mut grid,
                plane_o + u_right * h0 + v_up * v_val,
                plane_o + u_right * h1 + v_up * v_val,
                n_cam,
                grid_r,
                grid_r * 0.4,
            );
        }
    }

    // Axis titles cleanly above top horizontal ruler and left vertical ruler
    push_text(
        &mut axes,
        h_title,
        plane_o + u_right * ((h0 + h1) * 0.5) + v_up * (axis_h_v + max_span * 0.018 + char_h * 1.85),
        u_right,
        v_up,
        n_cam,
        char_h * 0.90,
    );
    push_text(
        &mut axes,
        v_title,
        plane_o + u_right * (axis_v_h - char_h * 0.9) + v_up * (axis_h_v + char_h * 0.85),
        u_right,
        v_up,
        n_cam,
        char_h * 0.90,
    );

    if grid.indices.is_empty() {
        // Fallback tiny bar if bounds collapsed below 1 major step
        push_bar(&mut grid, plane_o, plane_o + u_right * (line_r * 2.0), n_cam, grid_r, grid_r);
    }
    super::check_size(axes.positions.len(), axes.indices.len()).context("ruler axes overflow")?;
    super::check_size(grid.positions.len(), grid.indices.len()).context("ruler grid overflow")?;
    Ok((axes, grid))
}