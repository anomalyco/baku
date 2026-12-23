//! The SVG reader's number, unit and color-space helpers: the Rust port of
//! `io_curve_svg/svg_util.py` (units, srgb_to_linearrgb, check_points_equal,
//! parse_array_of_floats, read_float, parse_coord), with the same parsing rules so the same
//! attributes parse to the same numbers stock Blender gets.

/// `svg_util.units`: one SVG user unit in Blender units at 90 DPI.
pub fn units(unit: &str) -> Option<f64> {
    Some(match unit {
        "" => 1.0,
        "px" => 1.0,
        "in" => 90.0,
        "mm" => 90.0 / 25.4,
        "cm" => 90.0 / 2.54,
        "pt" => 1.25,
        "pc" => 15.0,
        "em" => 1.0,
        "ex" => 1.0,
        // Some DocBook files contain this.
        "INVALID" => 1.0,
        _ => return None,
    })
}

/// `svg_util.srgb_to_linearrgb`: the sRGB transfer function's inverse.
pub fn srgb_to_linearrgb(c: f64) -> f64 {
    if c < 0.04045 {
        if c < 0.0 { 0.0 } else { c * (1.0 / 12.92) }
    } else {
        ((c + 0.055) * (1.0 / 1.055)).powf(2.4)
    }
}

/// `svg_util.check_points_equal`: two points are the same within 1e-6 on both axes.
pub fn check_points_equal(a: (f64, f64), b: (f64, f64)) -> bool {
    (a.0 - b.0).abs() < 1e-6 && (a.1 - b.1).abs() < 1e-6
}

fn is_space(byte: u8) -> bool {
    // Python's str.isspace() includes more, but SVG number syntax only ever uses ASCII.
    byte.is_ascii_whitespace()
}

fn digit(byte: u8) -> bool {
    byte.is_ascii_digit()
}

/// The end of the number `-?\d+(\.\d*)?([eE][-+]?\d+)?` or `-?\.\d+([eE][-+]?\d+)?`
/// starting at `start`, as `svg_util.read_float`'s regex matches it.
fn number_end(bytes: &[u8], start: usize) -> Option<usize> {
    let n = bytes.len();
    let mut i = start;
    if i < n && bytes[i] == b'-' {
        i += 1;
    }
    let int_digits = {
        let begin = i;
        while i < n && digit(bytes[i]) {
            i += 1;
        }
        i - begin
    };
    if int_digits == 0 {
        // Only the ".92" spelling remains.
        if i >= n || bytes[i] != b'.' {
            return None;
        }
        i += 1;
        let begin = i;
        while i < n && digit(bytes[i]) {
            i += 1;
        }
        if i == begin {
            return None;
        }
    } else if i < n && bytes[i] == b'.' {
        i += 1;
        while i < n && digit(bytes[i]) {
            i += 1;
        }
    }
    if i < n && (bytes[i] == b'e' || bytes[i] == b'E') {
        let mut j = i + 1;
        if j < n && (bytes[j] == b'+' || bytes[j] == b'-') {
            j += 1;
        }
        let begin = j;
        while j < n && digit(bytes[j]) {
            j += 1;
        }
        if j > begin {
            i = j;
        }
    }
    Some(i)
}

/// `svg_util.read_float`: skip whitespace and commas, then read one number. Returns the
/// number's spelling and the index of the first character after it.
pub fn read_float(text: &str, start: usize) -> Result<(String, usize), String> {
    let (token, end) = read_float_span(text, start)?;
    Ok((token.to_owned(), end))
}

/// The same token as a slice of `text`, so a token table can borrow instead of allocating one
/// `String` per number.
pub fn read_float_span(text: &str, start: usize) -> Result<(&str, usize), String> {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut index = start.min(n);
    while index < n && (is_space(bytes[index]) || bytes[index] == b',') {
        index += 1;
    }
    if index == n {
        return Ok(("0", index));
    }
    let end = number_end(bytes, index).ok_or_else(|| {
        let tail: String = text[index..].chars().take(10).collect();
        format!("Invalid float value near {tail}")
    })?;
    Ok((&text[index..end], end))
}

/// `svg_util.value_to_float`: an empty spelling is zero.
pub fn value_to_float(token: &str) -> f64 {
    if token.is_empty() {
        0.0
    } else {
        // The token came from number_end, so it always parses; keep 0.0 if it does not.
        token.parse::<f64>().unwrap_or(0.0)
    }
}

/// `svg_util.parse_array_of_floats`: numbers plus one zero per comma that does not
/// separate a number, which is what the Python regex's `findall` yields for ",," and friends.
/// (Since 3.7 a non-empty match may start where an empty one just did, so a leading comma
/// yields both the empty value and the following comma's one.)
pub fn parse_array_of_floats(text: &str) -> Vec<f64> {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut out = Vec::new();
    let mut i = 0;
    let mut first_comma_checked = false;
    while i < n {
        if let Some(end) = number_end(bytes, i) {
            out.push(value_to_float(&text[i..end]));
            i = end;
            continue;
        }
        if i == 0 && !first_comma_checked {
            // ^\s*(?=,): leading whitespace before a comma is one missing value.
            first_comma_checked = true;
            let mut j = 0;
            while j < n && is_space(bytes[j]) {
                j += 1;
            }
            if j < n && bytes[j] == b',' {
                out.push(0.0);
                if j > i {
                    i = j;
                    continue;
                }
            }
        }
        if bytes[i] == b',' {
            let mut j = i + 1;
            while j < n && is_space(bytes[j]) {
                j += 1;
            }
            // ,\s*(?=,) or ,\s*$
            if j < n && bytes[j] == b',' {
                out.push(0.0);
                i = j;
                continue;
            }
            if j == n {
                out.push(0.0);
                i = j;
                continue;
            }
        }
        i += 1;
    }
    out
}

/// `import_svg.SVGParseCoord`: one coordinate component in the document's units, with
/// percentages resolved against `size`.
///
/// A coordinate that parses to a non-finite value (an overflowing exponent, for instance) is
/// rejected: it would poison every matrix and curve coordinate derived from it.
pub fn parse_coord(coord: &str, size: f64) -> Result<f64, String> {
    let (token, last_char) = read_float(coord, 0)?;
    let val = value_to_float(&token);
    if !val.is_finite() {
        return Err(format!("Non-finite coordinate '{token}' in '{coord}'"));
    }
    let unit = coord
        .get(last_char..)
        .ok_or_else(|| format!("Invalid float value near {coord}"))?
        .trim();
    let value = if unit == "%" {
        size / 100.0 * val
    } else {
        units(unit)
            .map(|scale| val * scale)
            .ok_or_else(|| format!("Invalid unit '{unit}'"))?
    };
    if !value.is_finite() {
        return Err(format!("Non-finite coordinate in '{coord}'"));
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Every case of io_curve_svg/svg_util_test.py, as Rust unit tests.

    fn floats(text: &str) -> Vec<f64> {
        parse_array_of_floats(text)
    }

    #[test]
    fn parse_array_of_floats_empty() {
        assert_eq!(floats(""), Vec::<f64>::new());
        assert_eq!(floats("    "), Vec::<f64>::new());
    }

    #[test]
    fn parse_array_of_floats_single_value() {
        assert_eq!(floats("123"), vec![123.0]);
        assert_eq!(floats(" \t  123    \t"), vec![123.0]);
    }

    #[test]
    fn parse_array_of_floats_single_value_exponent() {
        assert_eq!(floats("12e+3"), vec![12000.0]);
        assert_eq!(floats("12e-3"), vec![0.012]);
    }

    #[test]
    fn parse_array_of_floats_space_separated() {
        assert_eq!(floats("123 45 6 89"), vec![123.0, 45.0, 6.0, 89.0]);
        assert_eq!(floats("    123 45   6 89 "), vec![123.0, 45.0, 6.0, 89.0]);
    }

    #[test]
    fn parse_array_of_floats_comma_separated() {
        assert_eq!(floats("123,45,6,89"), vec![123.0, 45.0, 6.0, 89.0]);
        assert_eq!(floats("    123,45,6,89 "), vec![123.0, 45.0, 6.0, 89.0]);
    }

    #[test]
    fn parse_array_of_floats_mixed_separated() {
        assert_eq!(floats("123,45 6,89"), vec![123.0, 45.0, 6.0, 89.0]);
        assert_eq!(floats("    123   45,6,89 "), vec![123.0, 45.0, 6.0, 89.0]);
    }

    #[test]
    fn parse_array_of_floats_omitted_value_with_comma() {
        assert_eq!(floats("1,,3"), vec![1.0, 0.0, 3.0]);
        assert_eq!(floats(",,3"), vec![0.0, 0.0, 3.0]);
    }

    #[test]
    fn parse_array_of_floats_sign_as_separator() {
        assert_eq!(floats("1-3"), vec![1.0, -3.0]);
        assert_eq!(floats("1+3"), vec![1.0, 3.0]);
    }

    #[test]
    fn parse_array_of_floats_all_commas() {
        assert_eq!(floats(",,,"), vec![0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn parse_array_of_floats_decimal() {
        assert_eq!(floats("3.5"), vec![3.5]);
        assert_eq!(floats("2.75,8.5"), vec![2.75, 8.5]);
    }

    #[test]
    fn parse_array_of_floats_missing_decimal() {
        assert_eq!(floats(".92"), vec![0.92]);
        assert_eq!(floats(".92e+1"), vec![9.2]);
        assert_eq!(floats("-.92"), vec![-0.92]);
        assert_eq!(floats("-.92e+1"), vec![-9.2]);
    }

    #[test]
    fn read_float_empty() {
        assert_eq!(read_float("", 0).unwrap(), ("0".into(), 0));
        assert_eq!(read_float("    ", 0).unwrap(), ("0".into(), 4));
    }

    #[test]
    fn read_float_single_value() {
        assert_eq!(read_float("1.2", 0).unwrap(), ("1.2".into(), 3));
    }

    #[test]
    fn read_float_scientific_value() {
        assert_eq!(read_float("1.2e+3", 0).unwrap(), ("1.2e+3".into(), 6));
        assert_eq!(read_float("1.2e3", 0).unwrap(), ("1.2e3".into(), 5));
    }

    #[test]
    fn read_float_middle() {
        assert_eq!(read_float("1.2  3.4  5.6", 3).unwrap(), ("3.4".into(), 8));
    }

    #[test]
    fn read_float_comma() {
        assert_eq!(
            read_float("1.2  ,,3.4  5.6", 3).unwrap(),
            ("3.4".into(), 10)
        );
    }

    #[test]
    fn read_float_not_a_number() {
        assert!(read_float("1.2eV", 3).is_err());
    }

    #[test]
    fn read_float_missing_fractional() {
        assert_eq!(read_float("1.", 0).unwrap(), ("1.".into(), 2));
        assert_eq!(read_float("2. 3", 0).unwrap(), ("2.".into(), 2));
    }

    #[test]
    fn read_float_missing_decimal() {
        assert_eq!(read_float(".92", 0).unwrap(), (".92".into(), 3));
        assert_eq!(read_float("-.92", 0).unwrap(), ("-.92".into(), 4));
        assert_eq!(read_float(".92e+3", 0).unwrap(), (".92e+3".into(), 6));
        assert_eq!(read_float("-.92e+3", 0).unwrap(), ("-.92e+3".into(), 7));
        assert!(read_float(".", 0).is_err());
        assert!(read_float(".e+1", 0).is_err());
    }

    #[test]
    fn parse_coord_rejects_non_finite() {
        assert!(parse_coord("1e999", 200.0).is_err());
        assert!(parse_coord("1e999cm", 200.0).is_err());
    }

    #[test]
    fn parse_coord_cases() {
        assert_eq!(parse_coord("", 200.0).unwrap(), 0.0);
        assert_eq!(parse_coord("    ", 200.0).unwrap(), 0.0);
        assert_eq!(parse_coord("1.2", 200.0).unwrap(), 1.2);
        assert!((parse_coord("1.2cm", 200.0).unwrap() - 42.51968503937008).abs() < 1e-12);
        assert_eq!(parse_coord("1.2ex", 200.0).unwrap(), 1.2);
        assert_eq!(parse_coord("1.2%", 200.0).unwrap(), 2.4);
    }
}
