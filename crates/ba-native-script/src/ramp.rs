//! Linear RGBA color-ramp LUT sampled at Blender's 257 table positions.
//!
//! Blender evaluates `ColorBand` stops in storage order and clamps outside the
//! first and last stop. The Cycles worker consumes the same 257 RGBA samples,
//! so this module keeps the interpolation arithmetic in single precision just
//! like `BKE_colorband_evaluate`.

use crate::fallback;
use anyhow::{Context, Result, ensure};
use serde_json::Value;

const LUT_LEN: usize = 257;
const MAX_ELEMENTS: usize = 32;

#[derive(Clone, Copy)]
struct Stop {
    position: f32,
    color: [f32; 4],
}

fn number(value: &Value, what: &str) -> Result<f32> {
    let value = value
        .as_f64()
        .with_context(|| format!("expected {what} number"))? as f32;
    ensure!(value.is_finite(), "{what} must be finite");
    Ok(value)
}

fn evaluate(stops: &[Stop], x: f32) -> [f32; 4] {
    let first = stops[0];
    if stops.len() == 1 || x <= first.position {
        return first.color;
    }

    // Blender finds the first stop strictly to the right of x, then weights
    // that right stop by (1 - fac) and the previous left stop by fac.
    let Some(right_index) = stops.iter().position(|stop| stop.position > x) else {
        return stops[stops.len() - 1].color;
    };
    debug_assert!(right_index > 0);
    let left = stops[right_index - 1];
    let right = stops[right_index];
    let fac = if left.position != right.position {
        (x - right.position) / (left.position - right.position)
    } else {
        0.0
    };
    let mfac = 1.0 - fac;
    [
        mfac * right.color[0] + fac * left.color[0],
        mfac * right.color[1] + fac * left.color[1],
        mfac * right.color[2] + fac * left.color[2],
        mfac * right.color[3] + fac * left.color[3],
    ]
}

/// Expand a bpy color-ramp record into 257 RGBA entries matching Blender and
/// the Cycles worker's `color_ramp` input.
pub(crate) fn lut(ramp: &Value) -> Result<Vec<[f32; 4]>> {
    let fields = ramp.as_object().context("expected a color ramp object")?;
    for key in fields.keys() {
        match key.as_str() {
            "interpolation" | "elements" | "color_mode" | "hue_interpolation" | "active" => {}
            key => return Err(fallback(format!("unsupported color ramp option: {key}"))),
        }
    }
    if let Some(mode) = fields.get("color_mode") {
        let mode = mode.as_str().context("expected color_mode string")?;
        if mode != "RGB" {
            return Err(fallback(format!("color ramp color mode {mode}")));
        }
    }
    let interpolation = fields
        .get("interpolation")
        .context("color ramp missing interpolation")?
        .as_str()
        .context("color ramp interpolation must be a string")?;
    if interpolation != "LINEAR" {
        return Err(fallback(format!(
            "color ramp interpolation {interpolation}"
        )));
    }

    let elements = fields
        .get("elements")
        .and_then(Value::as_array)
        .context("expected a color ramp elements array")?;
    ensure!(!elements.is_empty(), "color ramp needs an element");
    ensure!(
        elements.len() <= MAX_ELEMENTS,
        "color ramp exceeds {MAX_ELEMENTS} elements"
    );

    let mut stops = Vec::with_capacity(elements.len());
    for element in elements {
        let fields = element
            .as_object()
            .context("expected a color ramp element object")?;
        let position = number(
            fields
                .get("position")
                .context("color ramp element missing position")?,
            "color ramp position",
        )?;
        let rgba = fields
            .get("color")
            .and_then(Value::as_array)
            .context("expected a color ramp element color array")?;
        ensure!(
            (3..=4).contains(&rgba.len()),
            "expected an RGB or RGBA color"
        );
        let mut color = [0.0; 4];
        color[3] = 1.0;
        for (slot, value) in color.iter_mut().zip(rgba) {
            *slot = number(value, "color component")?;
        }
        stops.push(Stop { position, color });
    }

    let mut samples = Vec::with_capacity(LUT_LEN);
    for index in 0..LUT_LEN {
        let x = index as f32 / (LUT_LEN - 1) as f32;
        samples.push(evaluate(&stops, x));
    }
    Ok(samples)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FallbackRequired;
    use serde_json::json;

    fn close(actual: [f32; 4], expected: [f32; 4]) {
        for channel in 0..4 {
            assert!(
                (actual[channel] - expected[channel]).abs() <= 1e-6,
                "channel {channel}: got {actual:?}, expected {expected:?}"
            );
        }
    }

    #[test]
    fn linear_lut_matches_blender_oracle() {
        // Ground truth from Blender's BKE_colorband_evaluate table at a/256.
        let ramp = json!({
            "interpolation": "LINEAR",
            "elements": [
                {"position": 0.0, "color": [0.0, 0.0, 0.0, 0.0]},
                {"position": 0.25, "color": [1.0, 0.0, 0.0, 0.5]},
                {"position": 0.6, "color": [0.0, 0.5, 1.0, 1.0]},
                {"position": 1.0, "color": [1.0, 1.0, 1.0, 1.0]},
            ],
        });
        let lut = lut(&ramp).expect("linear ramp");
        assert_eq!(lut.len(), 257);
        let expected = [
            (0, [0.0, 0.0, 0.0, 0.0]),
            (1, [0.015625, 0.0, 0.0, 0.0078125]),
            (32, [0.5, 0.0, 0.0, 0.25]),
            (64, [1.0, 0.0, 0.0, 0.5]),
            (65, [0.988839, 0.00558037, 0.0111607, 0.50558]),
            (96, [0.642857, 0.178571, 0.357143, 0.678571]),
            (128, [0.285714, 0.357143, 0.714286, 0.857143]),
            (153, [0.0066965, 0.496652, 0.993303, 0.996652]),
            (154, [0.00390619, 0.501953, 1.0, 1.0]),
            (192, [0.375, 0.6875, 1.0, 1.0]),
            (255, [0.990234, 0.995117, 1.0, 1.0]),
            (256, [1.0, 1.0, 1.0, 1.0]),
        ];
        for (index, color) in expected {
            close(lut[index], color);
        }
        // Worker upload layout: 257 little-endian RGBA f32 entries.
        let bytes: usize = lut.iter().map(|color| color.len() * 4).sum();
        assert_eq!(bytes, 257 * 16);
    }

    #[test]
    fn clamps_outside_endpoint_positions_like_blender() {
        let ramp = json!({
            "interpolation": "LINEAR",
            "elements": [
                {"position": 0.2, "color": [0.2, 0.4, 0.6, 0.25]},
                {"position": 0.8, "color": [0.8, 0.5, 0.1, 0.75]},
            ],
        });
        let lut = lut(&ramp).expect("clamped ramp");
        let expected = [
            (0, [0.2, 0.4, 0.6, 0.25]),
            (51, [0.2, 0.4, 0.6, 0.25]),
            (52, [0.203125, 0.400521, 0.597396, 0.252604]),
            (128, [0.5, 0.45, 0.35, 0.5]),
            (204, [0.796875, 0.499479, 0.102604, 0.747396]),
            (205, [0.8, 0.5, 0.1, 0.75]),
            (256, [0.8, 0.5, 0.1, 0.75]),
        ];
        for (index, color) in expected {
            close(lut[index], color);
        }
    }

    #[test]
    fn duplicate_positions_choose_the_later_stop() {
        let ramp = json!({
            "interpolation": "LINEAR",
            "elements": [
                {"position": 0.0, "color": [0.0, 0.0, 0.0, 1.0]},
                {"position": 0.5, "color": [1.0, 0.0, 0.0, 1.0]},
                {"position": 0.5, "color": [0.0, 0.0, 1.0, 1.0]},
            ],
        });
        let lut = lut(&ramp).expect("duplicate stops");
        let expected = [
            (0, [0.0, 0.0, 0.0, 1.0]),
            (64, [0.5, 0.0, 0.0, 1.0]),
            (127, [0.992188, 0.0, 0.0, 1.0]),
            (128, [0.0, 0.0, 1.0, 1.0]),
            (129, [0.0, 0.0, 1.0, 1.0]),
            (256, [0.0, 0.0, 1.0, 1.0]),
        ];
        for (index, color) in expected {
            close(lut[index], color);
        }
    }

    #[test]
    fn single_stop_and_rgb_alpha_default() {
        let ramp = json!({
            "interpolation": "LINEAR",
            "elements": [{"position": 0.4, "color": [0.25, 0.5, 0.75]}],
        });
        let lut = lut(&ramp).expect("single stop");
        assert_eq!(lut.len(), 257);
        for color in lut {
            assert_eq!(color, [0.25, 0.5, 0.75, 1.0]);
        }
    }

    #[test]
    fn unsupported_modes_require_fallback() {
        for interpolation in ["EASE", "CARDINAL", "B_SPLINE", "CONSTANT", "OTHER"] {
            let ramp = json!({
                "interpolation": interpolation,
                "elements": [
                    {"position": 0.0, "color": [0.0, 0.0, 0.0, 1.0]},
                    {"position": 1.0, "color": [1.0, 1.0, 1.0, 1.0]},
                ],
            });
            let error = lut(&ramp).expect_err("non-linear interpolation");
            assert!(
                error.downcast_ref::<FallbackRequired>().is_some(),
                "{interpolation} must request fallback"
            );
        }
        let hsv = json!({
            "interpolation": "LINEAR",
            "color_mode": "HSV",
            "elements": [
                {"position": 0.0, "color": [0.0, 0.0, 0.0, 1.0]},
                {"position": 1.0, "color": [1.0, 1.0, 1.0, 1.0]},
            ],
        });
        let error = lut(&hsv).expect_err("HSV blend");
        assert!(error.downcast_ref::<FallbackRequired>().is_some());
        let unknown = json!({
            "interpolation": "LINEAR",
            "elements": [{"position": 0.0, "color": [0.0, 0.0, 0.0, 1.0]}],
            "extra": 1,
        });
        let error = lut(&unknown).expect_err("unknown option");
        assert!(error.downcast_ref::<FallbackRequired>().is_some());
    }

    #[test]
    fn malformed_inputs_are_errors() {
        assert!(lut(&json!(null)).is_err());
        assert!(lut(&json!({"interpolation": "LINEAR", "elements": []})).is_err());
        assert!(
            lut(&json!({
                "interpolation": "LINEAR",
                "elements": [{"position": 0.0, "color": [0.0, 1.0]}],
            }))
            .is_err()
        );
        let too_many: Vec<Value> = (0..=MAX_ELEMENTS)
            .map(|index| {
                json!({
                    "position": index as f32 / MAX_ELEMENTS as f32,
                    "color": [0.0, 0.0, 0.0, 1.0],
                })
            })
            .collect();
        assert!(lut(&json!({"interpolation": "LINEAR", "elements": too_many})).is_err());
    }
}
