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
        '1' => &[
            [0.55, 0.05, 0.55, 0.95],
            [0.3, 0.78, 0.55, 0.95],
            [0.25, 0.05, 0.8, 0.05],
        ],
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
        '(' => &[
            [0.68, 0.98, 0.36, 0.72],
            [0.36, 0.72, 0.36, 0.28],
            [0.36, 0.28, 0.68, 0.02],
        ],
        ')' => &[
            [0.32, 0.98, 0.64, 0.72],
            [0.64, 0.72, 0.64, 0.28],
            [0.64, 0.28, 0.32, 0.02],
        ],
        ':' => &[
            [0.44, 0.66, 0.56, 0.66],
            [0.56, 0.66, 0.56, 0.78],
            [0.44, 0.78, 0.44, 0.66],
            [0.44, 0.22, 0.56, 0.22],
            [0.56, 0.22, 0.56, 0.34],
            [0.44, 0.34, 0.44, 0.22],
        ],
        'X' => &[[0.1, 0.05, 0.9, 0.95], [0.1, 0.95, 0.9, 0.05]],
        'Y' => &[
            [0.1, 0.95, 0.5, 0.48],
            [0.9, 0.95, 0.5, 0.48],
            [0.5, 0.48, 0.5, 0.05],
        ],
        'Z' => &[
            [0.1, 0.95, 0.9, 0.95],
            [0.9, 0.95, 0.1, 0.05],
            [0.1, 0.05, 0.9, 0.05],
        ],
        'F' => &[
            [0.15, 0.05, 0.15, 0.95],
            [0.15, 0.95, 0.85, 0.95],
            [0.15, 0.52, 0.72, 0.52],
        ],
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
        'K' => &[
            [0.15, 0.05, 0.15, 0.95],
            [0.85, 0.95, 0.15, 0.5],
            [0.15, 0.5, 0.85, 0.05],
        ],
        'm' => &[
            [0.1, 0.05, 0.1, 0.65],
            [0.1, 0.65, 0.9, 0.65],
            [0.5, 0.05, 0.5, 0.65],
            [0.9, 0.05, 0.9, 0.65],
        ],
        'c' => &[
            [0.85, 0.65, 0.15, 0.65],
            [0.15, 0.65, 0.15, 0.05],
            [0.15, 0.05, 0.85, 0.05],
        ],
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
    ensure!(
        min_v.is_finite() && max_v.is_finite() && min_v.cmple(max_v).all(),
        "invalid ruler bounds"
    );
    let view = opts["view"].as_str().unwrap_or("front");
    let span = (max_v - min_v).max(Vec3::splat(1e-3));
    let max_span = span.max_element();
    ensure!(max_span.is_finite() && max_span > 0.0, "invalid ruler bounds");

    let (major, minor, decimals) = choose_steps(max_span);
    let line_r = (max_span * 0.0019).max(1e-5);
    let grid_r = (max_span * 0.00085).max(1e-5);
    let char_h = (max_span * 0.026).max(1e-4);
    let pad = max_span * 0.045;

    // Frame: (u_right, v_up, n_cam, h_min, h_max, v_min, v_max, plane_o, h_title, v_title)
    let (u_right, v_up, n_cam, h_min, h_max, v_min, v_max, plane_o, h_title, v_title) = match view {
        "side" | "right" => (
            Vec3::Y,
            Vec3::Z,
            Vec3::X,
            min_v.y,
            max_v.y,
            min_v.z,
            max_v.z,
            Vec3::new(max_v.x + max_span * 0.015, 0.0, 0.0),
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
            Vec3::new(min_v.x - max_span * 0.015, 0.0, 0.0),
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
            Vec3::new(0.0, max_v.y + max_span * 0.015, 0.0),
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
            Vec3::new(0.0, 0.0, max_v.z + max_span * 0.015),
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
            Vec3::new(0.0, min_v.y - max_span * 0.015, 0.0),
            "X(m)",
            "Z(m)",
        ),
    };

    let h0 = (h_min / major).floor() * major;
    let h1 = (h_max / major).ceil() * major;
    let v0 = (v_min / major).floor() * major;
    let v1 = (v_max / major).ceil() * major;

    // Place horizontal X/Y ruler along the TOP edge so ground planes at z=0 never occlude it!
    let axis_h_v = v1 + pad * 0.55;
    let axis_v_h = h0 - pad * 0.65;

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
        let tick_len = if is_maj {
            max_span * 0.018
        } else {
            max_span * 0.009
        };
        let p_bot = plane_o + u_right * h_val + v_up * axis_h_v;
        let p_top = p_bot + v_up * tick_len;
        push_bar(
            &mut axes,
            p_bot,
            p_top,
            n_cam,
            if is_maj { line_r } else { line_r * 0.7 },
            line_r * 0.4,
        );

        if is_maj {
            let world_val = if matches!(view, "left" | "back") {
                -h_val
            } else {
                h_val
            };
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
        let tick_len = if is_maj {
            max_span * 0.020
        } else {
            max_span * 0.010
        };
        let p_right = plane_o + u_right * axis_v_h + v_up * v_val;
        let p_left = p_right - u_right * tick_len;
        push_bar(
            &mut axes,
            p_right,
            p_left,
            n_cam,
            if is_maj { line_r } else { line_r * 0.7 },
            line_r * 0.4,
        );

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
        plane_o
            + u_right * ((h0 + h1) * 0.5)
            + v_up * (axis_h_v + max_span * 0.018 + char_h * 1.85),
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
        push_bar(
            &mut grid,
            plane_o,
            plane_o + u_right * (line_r * 2.0),
            n_cam,
            grid_r,
            grid_r,
        );
    }
    super::check_size(axes.positions.len(), axes.indices.len()).context("ruler axes overflow")?;
    super::check_size(grid.positions.len(), grid.indices.len()).context("ruler grid overflow")?;
    Ok((axes, grid))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Draft, vm};
    use serde_json::json;

    fn assert_valid_mesh(g: &Geometry, label: &str) -> (Vec3, Vec3) {
        assert!(!g.positions.is_empty(), "{label}: empty positions");
        assert!(!g.indices.is_empty(), "{label}: empty indices");
        let n = g.positions.len() as u32;
        for &p in &g.positions {
            assert!(
                p.iter().all(|v| v.is_finite()),
                "{label}: non-finite vertex {p:?}"
            );
        }
        for &tri in &g.indices {
            assert!(
                tri[0] < n && tri[1] < n && tri[2] < n,
                "{label}: out-of-bounds triangle {tri:?} for {n} vertices"
            );
            let a = Vec3::from_array(g.positions[tri[0] as usize]);
            let b = Vec3::from_array(g.positions[tri[1] as usize]);
            let c = Vec3::from_array(g.positions[tri[2] as usize]);
            let area2 = (b - a).cross(c - a).length();
            assert!(area2 > 0.0, "{label}: degenerate triangle {tri:?}");
        }
        super::super::bounds(g)
    }

    #[test]
    fn build_ortho_rulers_front_side_top_back_left_planes_and_bounds() -> Result<()> {
        for (min_arr, max_arr) in [
            ([-0.14_f32, -0.10, 0.0], [0.16_f32, 0.12, 0.42]),
            ([1.15_f32, 2.05, 0.10], [1.65_f32, 2.55, 0.85]),
        ] {
            let min_v = Vec3::from_array(min_arr);
            let max_v = Vec3::from_array(max_arr);

            // Front view (-Y camera): rulers sit strictly in front of min.y, horizontal ruler above max.z
            let (ax_f, gr_f) =
                build_ortho_rulers(&json!({ "min": min_arr, "max": max_arr, "view": "front" }))?;
            let (ax_f_lo, ax_f_hi) = assert_valid_mesh(&ax_f, "front.axes");
            let (_gr_f_lo, gr_f_hi) = assert_valid_mesh(&gr_f, "front.grid");
            assert!(
                ax_f_hi.y < min_v.y && gr_f_hi.y < min_v.y,
                "front rulers must sit in front of -Y face: axes_hi={ax_f_hi:?}, min={min_v:?}"
            );
            assert!(ax_f_lo.x < min_v.x && ax_f_hi.x >= max_v.x);
            assert!(ax_f_hi.z > max_v.z, "top spine must clear subject max.z");

            // Side / Right view (+X camera): rulers sit strictly in front of max.x, spanning Y and Z
            let (ax_s, gr_s) =
                build_ortho_rulers(&json!({ "min": min_arr, "max": max_arr, "view": "side" }))?;
            let (ax_s_lo, ax_s_hi) = assert_valid_mesh(&ax_s, "side.axes");
            let (gr_s_lo, _gr_s_hi) = assert_valid_mesh(&gr_s, "side.grid");
            assert!(
                ax_s_lo.x > max_v.x && gr_s_lo.x > max_v.x,
                "side rulers must sit in front of +X face: axes_lo={ax_s_lo:?}, max={max_v:?}"
            );
            assert!(ax_s_lo.y < min_v.y && ax_s_hi.y >= max_v.y);
            assert!(ax_s_hi.z > max_v.z);

            // Top view (+Z camera): rulers sit strictly above max.z, spanning X and Y
            let (ax_t, gr_t) =
                build_ortho_rulers(&json!({ "min": min_arr, "max": max_arr, "view": "top" }))?;
            let (ax_t_lo, ax_t_hi) = assert_valid_mesh(&ax_t, "top.axes");
            let (gr_t_lo, _gr_t_hi) = assert_valid_mesh(&gr_t, "top.grid");
            assert!(
                ax_t_lo.z > max_v.z && gr_t_lo.z > max_v.z,
                "top rulers must sit above +Z face: axes_lo={ax_t_lo:?}, max={max_v:?}"
            );
            assert!(ax_t_lo.x < min_v.x && ax_t_hi.x >= max_v.x);
            assert!(ax_t_lo.y <= min_v.y && ax_t_hi.y > max_v.y);

            // Back (+Y) and Left (-X) views
            let (ax_b, gr_b) =
                build_ortho_rulers(&json!({ "min": min_arr, "max": max_arr, "view": "back" }))?;
            let (ax_b_lo, _) = assert_valid_mesh(&ax_b, "back.axes");
            let (gr_b_lo, _) = assert_valid_mesh(&gr_b, "back.grid");
            assert!(ax_b_lo.y > max_v.y && gr_b_lo.y > max_v.y);

            let (ax_l, gr_l) =
                build_ortho_rulers(&json!({ "min": min_arr, "max": max_arr, "view": "left" }))?;
            let (_, ax_l_hi) = assert_valid_mesh(&ax_l, "left.axes");
            let (_, gr_l_hi) = assert_valid_mesh(&gr_l, "left.grid");
            assert!(ax_l_hi.x < min_v.x && gr_l_hi.x < min_v.x);
        }
        Ok(())
    }

    #[test]
    fn build_ortho_rulers_scale_tiers_flat_bounds_and_validation() -> Result<()> {
        for span in [0.05_f32, 0.30, 0.90, 2.20, 6.00] {
            let (ax, gr) = build_ortho_rulers(&json!({
                "min": [-span * 0.5, -span * 0.5, 0.0],
                "max": [span * 0.5, span * 0.5, span],
                "view": "front",
            }))?;
            assert_valid_mesh(&ax, "tier.axes");
            assert_valid_mesh(&gr, "tier.grid");
        }
        // Degenerate zero-thickness Z slab still emits valid non-empty axes and grid
        let (ax_flat, gr_flat) = build_ortho_rulers(&json!({
            "min": [-0.2, -0.2, 0.0],
            "max": [0.2, 0.2, 0.0],
            "view": "front",
        }))?;
        assert_valid_mesh(&ax_flat, "flat.axes");
        assert_valid_mesh(&gr_flat, "flat.grid");

        // Inverted bounds are rejected
        assert!(build_ortho_rulers(&json!({
            "min": [1.0, 0.0, 0.0],
            "max": [-1.0, 1.0, 1.0],
            "view": "front",
        }))
        .is_err());

        assert_eq!(format_coord(0.0, 2), "0");
        assert_eq!(format_coord(-0.000_001, 2), "0");
        assert_eq!(format_coord(0.25, 2), "0.25");
        assert_eq!(format_coord(-0.10, 2), "-0.1");
        Ok(())
    }

    #[test]
    fn studio_and_rulers_wiring_keeps_hero_clean_and_overlays_ortho_views() -> Result<()> {
        let mut draft = Draft::default();

        // 1. 3/4 hero view with `studio(..., { rulers: true })` stays completely clean of ruler meshes
        let hero = vm::run(
            &mut draft,
            &json!({
                "code": r#"
                    const { box, studio, frame, qa, doc } = ba.shape;
                    box(0.24, 0.18, 0.36).z0(0).mat("ceramic").put("Pillar");
                    studio("product", { rulers: true });
                    frame("all", { view: "hero" });
                    return { qa: qa(), parts: doc.list().length };
                "#
            }),
        )?;
        assert_eq!(hero["result"]["qa"]["geometryOk"], true);
        assert_eq!(hero["result"]["qa"]["parts"], 1);
        assert_eq!(hero["result"]["parts"], 1);
        assert!(
            !draft
                .doc
                .meshes
                .iter()
                .any(|m| m.name.starts_with("__StudioRuler")),
            "3/4 hero view must not spawn ortho rulers"
        );

        // 2. Switching to ortho views (front -> side -> top) spawns/updates camera-only rulers,
        //    keeps qa() & GLB model export clean, and compiles valid BSG1 shader graphs.
        for view in ["front", "side", "top"] {
            let res = vm::run(
                &mut draft,
                &json!({
                    "code": format!(
                        r#"
                        const {{ frame, qa, doc }} = ba.shape;
                        frame("all", {{ view: "{view}" }});
                        return {{ qa: qa(), listLen: doc.list().length, infoParts: doc.info().parts }};
                        "#
                    )
                }),
            )?;
            assert_eq!(res["result"]["qa"]["geometryOk"], true, "{view}: {res}");
            assert_eq!(res["result"]["qa"]["parts"], 1, "{view}: rulers leaked into qa()");
            assert_eq!(res["result"]["listLen"], 1, "{view}: rulers leaked into doc.list()");
            assert_eq!(res["result"]["infoParts"], 1, "{view}: rulers leaked into doc.info()");
            assert_eq!(
                draft
                    .doc
                    .meshes
                    .iter()
                    .filter(|m| m.name == "__StudioRulerAxes" || m.name == "__StudioRulerGrid")
                    .count(),
                2,
                "{view}: expected axes and grid ruler meshes"
            );
            // Full render session compiles LightPath.isCameraRay materials into BSG1 cleanly,
            // while model() strips all studioRig objects (ground + ortho rulers) leaving only Pillar.
            let _render_session = crate::graph::session(&draft.doc)?;
            let model_scene = crate::graph::model(&draft.doc)?;
            let exported_meshes = model_scene
                .entities
                .values()
                .filter(|e| model_scene.meshes.contains_key(&e.geometry))
                .count();
            assert_eq!(
                exported_meshes,
                1,
                "{view}: studioRig rulers must be stripped from exported GLB model scene"
            );
        }

        // 3. Returning to 3/4 hero view strips ortho rulers (multi-tile contact-sheet hero stays clean)
        vm::run(
            &mut draft,
            &json!({ "code": r#"ba.shape.frame("all", { view: "hero" });"# }),
        )?;
        assert!(
            !draft
                .doc
                .meshes
                .iter()
                .any(|m| m.name.starts_with("__StudioRuler")),
            "returning to hero view must remove ortho rulers"
        );

        // 4. `rulers(true)` / `rulers(false)` standalone toggle removes active ortho rulers immediately
        vm::run(
            &mut draft,
            &json!({ "code": r#"ba.shape.rulers(true); ba.shape.frame("all", { view: "front" });"# }),
        )?;
        assert!(
            draft
                .doc
                .meshes
                .iter()
                .any(|m| m.name == "__StudioRulerAxes")
        );
        vm::run(&mut draft, &json!({ "code": r#"ba.shape.rulers(false);"# }))?;
        assert!(
            !draft
                .doc
                .meshes
                .iter()
                .any(|m| m.name.starts_with("__StudioRuler")),
            "rulers(false) must immediately remove existing ortho ruler objects"
        );

        Ok(())
    }
}