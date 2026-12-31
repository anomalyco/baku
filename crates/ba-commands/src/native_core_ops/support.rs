//! Parameter readers, error constructors and rounding shared by the native handlers.

use ba_core::dom::ShimError;
use ba_core::engine_abi::{CommandError, ErrorCode};
use serde_json::Value;

pub(crate) fn validation(message: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::ValidationError, message)
}

pub(crate) fn not_found(message: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::NotFound, message)
}

pub(crate) fn invalid_state(message: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::InvalidState, message)
}

/// An engine failure as the protocol reports it.
pub(crate) fn shim(error: ShimError) -> CommandError {
    error.command_error()
}

pub(crate) fn str_param<'a>(params: &'a Value, key: &str) -> Option<&'a str> {
    params.get(key).and_then(Value::as_str)
}

pub(crate) fn bool_param(params: &Value, key: &str, default: bool) -> bool {
    params.get(key).and_then(Value::as_bool).unwrap_or(default)
}

pub(crate) fn f64_param(params: &Value, key: &str) -> Option<f64> {
    params.get(key).and_then(Value::as_f64)
}

/// An integer as the spec validator admits one: a JSON integer in `i64`, or a float with no
/// fraction that fits (`48.0`). Anything else, a `u64` beyond `i64` included, is not one.
pub(crate) fn i64_param(params: &Value, key: &str) -> Option<i64> {
    let number = params.get(key)?.as_number()?;
    if let Some(n) = number.as_i64() {
        return Some(n);
    }
    // 2^63 is the first float beyond `i64`; every integral float below it converts exactly.
    const LIMIT: f64 = 9_223_372_036_854_775_808.0;
    number
        .as_f64()
        .filter(|_| !number.is_u64())
        .filter(|n| n.fract() == 0.0 && (-LIMIT..LIMIT).contains(n))
        .map(|n| n as i64)
}
/// A list of names, from one string or an array of strings.
pub(crate) fn str_list(params: &Value, key: &str) -> Option<Vec<String>> {
    match params.get(key)? {
        Value::String(name) => Some(vec![name.clone()]),
        Value::Array(items) => Some(
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect(),
        ),
        _ => None,
    }
}

/// Exactly three finite numbers, or why the parameter is not a vector.
pub(crate) fn vec3_param(params: &Value, key: &str) -> Result<Option<[f64; 3]>, CommandError> {
    let Some(value) = params.get(key).filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let numbers: Option<Vec<f64>> = value.as_array().and_then(|items| {
        items
            .iter()
            .map(|item| item.as_f64().filter(|n| n.is_finite()))
            .collect()
    });
    numbers
        .and_then(|numbers| <[f64; 3]>::try_from(numbers).ok())
        .map(Some)
        .ok_or_else(|| validation(format!("'{key}' must be an array of three finite numbers")))
}

/// Rounded to `digits` decimals; negative zero becomes zero. A value too large to scale is
/// already a whole number at that precision and is returned as it is.
pub(crate) fn round(value: f64, digits: i32) -> f64 {
    let scale = 10f64.powi(digits);
    let rounded = (value * scale).round() / scale;
    if !rounded.is_finite() {
        value
    } else if rounded == 0.0 {
        0.0
    } else {
        rounded
    }
}
pub(crate) fn round3(v: [f64; 3], digits: i32) -> [f64; 3] {
    v.map(|x| round(x, digits))
}

pub(crate) fn elapsed_ms(started: std::time::Instant) -> f64 {
    round(started.elapsed().as_secs_f64() * 1000.0, 2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn integers_are_read_as_the_validator_admits_them() {
        let read = |value: Value| i64_param(&json!({"n": value}), "n");
        assert_eq!(read(json!(48)), Some(48));
        assert_eq!(read(json!(-7)), Some(-7));
        assert_eq!(read(json!(48.0)), Some(48));
        assert_eq!(read(json!(-0.0)), Some(0));
        assert_eq!(read(json!(1e15)), Some(1_000_000_000_000_000));
        assert_eq!(read(json!(i64::MAX)), Some(i64::MAX));
        assert_eq!(read(json!(i64::MIN)), Some(i64::MIN));
        assert_eq!(read(json!(-9_223_372_036_854_775_808.0)), Some(i64::MIN));
        for not_an_integer in [
            json!(48.5),
            json!(u64::MAX),
            json!(i64::MAX as u64 + 1),
            json!(9_223_372_036_854_775_808.0),
            json!(1e300),
            json!("48"),
            json!(true),
            json!(null),
            json!([48]),
        ] {
            assert_eq!(read(not_an_integer.clone()), None, "{not_an_integer}");
        }
        assert_eq!(i64_param(&json!({}), "n"), None);
    }

    #[test]
    fn a_vector_is_exactly_three_finite_numbers() {
        let read = |value: Value| vec3_param(&json!({"v": value}), "v");
        assert_eq!(read(json!([1, 2.5, -3])).unwrap(), Some([1.0, 2.5, -3.0]));
        assert_eq!(read(json!(null)).unwrap(), None);
        assert_eq!(vec3_param(&json!({}), "v").unwrap(), None);
        for malformed in [
            json!([1.0, null, 2.0, 3.0]),
            json!([1.0, "x", 2.0, 3.0]),
            json!([1.0, 2.0]),
            json!([1.0, 2.0, 3.0, 4.0]),
            json!([1.0, 2.0, "3"]),
            json!([1.0, 2.0, [3.0]]),
            json!([1.0, 2.0, null]),
            json!("1,2,3"),
            json!({"x": 1, "y": 2, "z": 3}),
            json!(1.0),
        ] {
            let error = read(malformed.clone()).expect_err("malformed vector");
            assert_eq!(error.code, ErrorCode::ValidationError, "{malformed}");
            assert_eq!(
                error.message,
                "'v' must be an array of three finite numbers"
            );
        }
    }

    #[test]
    fn rounding_stays_finite() {
        assert_eq!(round(1.23456, 3), 1.235);
        assert_eq!(round(-0.0004, 3), 0.0);
        assert!(round(-0.0004, 3).is_sign_positive());
        assert_eq!(round(1234.5, -2), 1200.0);
        for huge in [f64::MAX, -f64::MAX, f64::MAX / 10.0, 1e306] {
            for digits in [0, 2, 3, 6, 9] {
                let rounded = round(huge, digits);
                assert!(rounded.is_finite(), "{huge} to {digits} digits");
                assert_eq!(rounded, huge);
            }
        }
        assert_eq!(
            round3([f64::MAX, 0.12345, -1e308], 4),
            [f64::MAX, 0.1235, -1e308]
        );
        assert!(
            serde_json::to_value(round(f64::MAX, 6))
                .unwrap()
                .is_number()
        );
    }
}
