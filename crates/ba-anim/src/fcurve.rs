//! Blender-compatible F-Curve evaluation.
//!
//! Mirrors `fcurve_eval_keyframes()`, `fcurve_eval_samples()`, the Bezier time
//! solver and the Cycles modifier from Blender 5.3 (`fcurve.cc` and
//! `fmodifier.cc`). Arithmetic is deliberately kept in `f32`/`f64` in the same
//! order as the reference implementation so that borderline roots and easing
//! values stay bit-compatible.

use crate::fmodifier::{Noise, evaluate_value};
use anyhow::{Result, ensure};
use ba_data_abi::blend::rig::{FCurve, Keyframe};

const FCURVE_MOD_OFF: i32 = 1 << 6;
const FCURVE_INT_VALUES: i32 = 1 << 11;
const FCURVE_DISCRETE_VALUES: i32 = 1 << 12;

const FCURVE_EXTRAPOLATE_CONSTANT: i32 = 0;

const BEZT_IPO_CONST: u8 = 0;
const BEZT_IPO_LIN: u8 = 1;
const BEZT_IPO_BEZ: u8 = 2;
const BEZT_IPO_BACK: u8 = 3;
const BEZT_IPO_BOUNCE: u8 = 4;
const BEZT_IPO_CIRC: u8 = 5;
const BEZT_IPO_CUBIC: u8 = 6;
const BEZT_IPO_ELASTIC: u8 = 7;
const BEZT_IPO_EXPO: u8 = 8;
const BEZT_IPO_QUAD: u8 = 9;
const BEZT_IPO_QUART: u8 = 10;
const BEZT_IPO_QUINT: u8 = 11;
const BEZT_IPO_SINE: u8 = 12;

const BEZT_IPO_EASE_IN: u8 = 1;
const BEZT_IPO_EASE_OUT: u8 = 2;
const BEZT_IPO_EASE_IN_OUT: u8 = 3;

const FCM_EXTRAPOLATE_CYCLIC_OFFSET: i32 = 2;
const FCM_EXTRAPOLATE_MIRROR: i32 = 3;

const PI: f32 = std::f32::consts::PI;
const FRAC_PI_2: f32 = std::f32::consts::FRAC_PI_2;

/// Evaluate an F-Curve at `frame`.
///
/// The frame is first passed through the Cycles modifier (when present and
/// enabled), evaluated against the Bezier/sampled curve, and finally adjusted
/// by the modifier's value offset and the integer-value flag.
pub fn evaluate(curve: &FCurve, frame: f32) -> Result<f32> {
    evaluate_with(curve, frame, &[])
}

/// [`evaluate`] followed by the curve's Noise value modifiers, which run
/// before integer rounding (`evaluate_fcurve_ex()`).
pub fn evaluate_with(curve: &FCurve, frame: f32, noise: &[Noise]) -> Result<f32> {
    validate(curve, frame)?;
    let keys = &curve.keyframes;
    if keys.is_empty() {
        let mut value = 0.0;
        if curve.flag & FCURVE_MOD_OFF == 0 && !noise.is_empty() {
            value = evaluate_value(noise, value, frame);
            if curve.flag & FCURVE_INT_VALUES != 0 {
                value = (value + 0.5).floor();
            }
        }
        return Ok(value);
    }

    let cycles_active = curve.cycles.is_some() && curve.flag & FCURVE_MOD_OFF == 0;
    let (eval_time, y_offset) = if cycles_active {
        cycles_time(curve, keys, frame)
    } else {
        (frame, 0.0)
    };

    let mut value = if keys[0].sampled {
        eval_samples(keys, eval_time)
    } else {
        eval_keyframes(curve, keys, eval_time)
    };

    if cycles_active {
        value += y_offset;
    }
    if curve.flag & FCURVE_MOD_OFF == 0 {
        value = evaluate_value(noise, value, eval_time);
    }
    if curve.flag & FCURVE_INT_VALUES != 0 {
        value = (value + 0.5).floor();
    }
    ensure!(value.is_finite(), "nonfinite F-Curve result");
    Ok(value)
}

fn validate(curve: &FCurve, frame: f32) -> Result<()> {
    ensure!(frame.is_finite(), "non-finite f-curve frame");
    let mut previous = f32::NEG_INFINITY;
    for (index, key) in curve.keyframes.iter().enumerate() {
        ensure!(
            key.frame.is_finite()
                && key.value.is_finite()
                && key.back.is_finite()
                && key.amplitude.is_finite()
                && key.period.is_finite()
                && key.handle_left[0].is_finite()
                && key.handle_left[1].is_finite()
                && key.handle_right[0].is_finite()
                && key.handle_right[1].is_finite(),
            "non-finite f-curve keyframe at index {index}"
        );
        ensure!(
            key.frame >= previous,
            "f-curve keyframes are not ordered at index {index}"
        );
        previous = key.frame;
    }
    Ok(())
}

fn eval_keyframes(curve: &FCurve, keys: &[Keyframe], evaltime: f32) -> f32 {
    if evaltime <= keys[0].frame {
        return eval_extrapolate(curve, keys, evaltime, 0, 1);
    }
    let last = keys.len() - 1;
    if keys[last].frame <= evaltime {
        return eval_extrapolate(curve, keys, evaltime, last, -1);
    }
    eval_interpolate(curve, keys, evaltime)
}

fn eval_extrapolate(
    curve: &FCurve,
    keys: &[Keyframe],
    evaltime: f32,
    endpoint_offset: usize,
    direction: isize,
) -> f32 {
    let endpoint = &keys[endpoint_offset];
    if endpoint.interpolation == BEZT_IPO_CONST
        || curve.extend == FCURVE_EXTRAPOLATE_CONSTANT
        || curve.flag & FCURVE_DISCRETE_VALUES != 0
    {
        return endpoint.value;
    }

    if endpoint.interpolation == BEZT_IPO_LIN {
        if keys.len() == 1 {
            return endpoint.value;
        }
        let neighbor_index = if direction > 0 {
            endpoint_offset + 1
        } else {
            endpoint_offset - 1
        };
        let neighbor = &keys[neighbor_index];
        let dx = endpoint.frame - evaltime;
        let mut fac = neighbor.frame - endpoint.frame;
        if fac == 0.0 {
            return endpoint.value;
        }
        fac = (neighbor.value - endpoint.value) / fac;
        return endpoint.value - (fac * dx);
    }

    let handle = if direction > 0 {
        endpoint.handle_left
    } else {
        endpoint.handle_right
    };
    let dx = endpoint.frame - evaltime;
    let mut fac = endpoint.frame - handle[0];
    if fac == 0.0 {
        return endpoint.value;
    }
    fac = (endpoint.value - handle[1]) / fac;
    endpoint.value - (fac * dx)
}

fn eval_interpolate(curve: &FCurve, keys: &[Keyframe], evaltime: f32) -> f32 {
    let (index, exact) = bezier_search(keys, evaltime, 0.0001);
    if exact {
        return keys.get(index).map_or(0.0, |key| key.value);
    }
    let Some(bezt) = keys.get(index) else {
        return 0.0;
    };
    let prevbezt = if index > 0 { &keys[index - 1] } else { bezt };

    if (bezt.frame - evaltime).abs() < 1.0e-8 {
        return bezt.value;
    }
    if evaltime < prevbezt.frame || bezt.frame < evaltime {
        return 0.0;
    }

    let begin = prevbezt.value;
    let change = bezt.value - prevbezt.value;
    let duration = bezt.frame - prevbezt.frame;
    let time = evaltime - prevbezt.frame;

    if prevbezt.interpolation == BEZT_IPO_CONST
        || curve.flag & FCURVE_DISCRETE_VALUES != 0
        || duration == 0.0
    {
        return prevbezt.value;
    }

    match prevbezt.interpolation {
        BEZT_IPO_BEZ => eval_bezier_segment(prevbezt, bezt, evaltime),
        BEZT_IPO_LIN => ease_linear(time, begin, change, duration),
        BEZT_IPO_BACK => match prevbezt.easing {
            BEZT_IPO_EASE_IN => ease_back_in(time, begin, change, duration, prevbezt.back),
            BEZT_IPO_EASE_OUT => ease_back_out(time, begin, change, duration, prevbezt.back),
            BEZT_IPO_EASE_IN_OUT => ease_back_in_out(time, begin, change, duration, prevbezt.back),
            _ => ease_back_out(time, begin, change, duration, prevbezt.back),
        },
        BEZT_IPO_BOUNCE => match prevbezt.easing {
            BEZT_IPO_EASE_IN => ease_bounce_in(time, begin, change, duration),
            BEZT_IPO_EASE_OUT => ease_bounce_out(time, begin, change, duration),
            BEZT_IPO_EASE_IN_OUT => ease_bounce_in_out(time, begin, change, duration),
            _ => ease_bounce_out(time, begin, change, duration),
        },
        BEZT_IPO_CIRC => match prevbezt.easing {
            BEZT_IPO_EASE_IN => ease_circ_in(time, begin, change, duration),
            BEZT_IPO_EASE_OUT => ease_circ_out(time, begin, change, duration),
            BEZT_IPO_EASE_IN_OUT => ease_circ_in_out(time, begin, change, duration),
            _ => ease_circ_in(time, begin, change, duration),
        },
        BEZT_IPO_CUBIC => match prevbezt.easing {
            BEZT_IPO_EASE_IN => ease_cubic_in(time, begin, change, duration),
            BEZT_IPO_EASE_OUT => ease_cubic_out(time, begin, change, duration),
            BEZT_IPO_EASE_IN_OUT => ease_cubic_in_out(time, begin, change, duration),
            _ => ease_cubic_in(time, begin, change, duration),
        },
        BEZT_IPO_ELASTIC => match prevbezt.easing {
            BEZT_IPO_EASE_IN => ease_elastic_in(
                time,
                begin,
                change,
                duration,
                prevbezt.amplitude,
                prevbezt.period,
            ),
            BEZT_IPO_EASE_OUT => ease_elastic_out(
                time,
                begin,
                change,
                duration,
                prevbezt.amplitude,
                prevbezt.period,
            ),
            BEZT_IPO_EASE_IN_OUT => ease_elastic_in_out(
                time,
                begin,
                change,
                duration,
                prevbezt.amplitude,
                prevbezt.period,
            ),
            _ => ease_elastic_out(
                time,
                begin,
                change,
                duration,
                prevbezt.amplitude,
                prevbezt.period,
            ),
        },
        BEZT_IPO_EXPO => match prevbezt.easing {
            BEZT_IPO_EASE_IN => ease_expo_in(time, begin, change, duration),
            BEZT_IPO_EASE_OUT => ease_expo_out(time, begin, change, duration),
            BEZT_IPO_EASE_IN_OUT => ease_expo_in_out(time, begin, change, duration),
            _ => ease_expo_in(time, begin, change, duration),
        },
        BEZT_IPO_QUAD => match prevbezt.easing {
            BEZT_IPO_EASE_IN => ease_quad_in(time, begin, change, duration),
            BEZT_IPO_EASE_OUT => ease_quad_out(time, begin, change, duration),
            BEZT_IPO_EASE_IN_OUT => ease_quad_in_out(time, begin, change, duration),
            _ => ease_quad_in(time, begin, change, duration),
        },
        BEZT_IPO_QUART => match prevbezt.easing {
            BEZT_IPO_EASE_IN => ease_quart_in(time, begin, change, duration),
            BEZT_IPO_EASE_OUT => ease_quart_out(time, begin, change, duration),
            BEZT_IPO_EASE_IN_OUT => ease_quart_in_out(time, begin, change, duration),
            _ => ease_quart_in(time, begin, change, duration),
        },
        BEZT_IPO_QUINT => match prevbezt.easing {
            BEZT_IPO_EASE_IN => ease_quint_in(time, begin, change, duration),
            BEZT_IPO_EASE_OUT => ease_quint_out(time, begin, change, duration),
            BEZT_IPO_EASE_IN_OUT => ease_quint_in_out(time, begin, change, duration),
            _ => ease_quint_in(time, begin, change, duration),
        },
        BEZT_IPO_SINE => match prevbezt.easing {
            BEZT_IPO_EASE_IN => ease_sine_in(time, begin, change, duration),
            BEZT_IPO_EASE_OUT => ease_sine_out(time, begin, change, duration),
            BEZT_IPO_EASE_IN_OUT => ease_sine_in_out(time, begin, change, duration),
            _ => ease_sine_in(time, begin, change, duration),
        },
        _ => prevbezt.value,
    }
}

fn is_eqt(a: f32, b: f32, threshold: f32) -> bool {
    if a > b {
        a - b <= threshold
    } else {
        b - a <= threshold
    }
}

/// Port of `BKE_fcurve_bezt_binarysearch_index_ex()`.
fn bezier_search(keys: &[Keyframe], frame: f32, threshold: f32) -> (usize, bool) {
    if keys.is_empty() {
        return (0, false);
    }
    let first = keys[0].frame;
    if is_eqt(frame, first, threshold) {
        return (0, true);
    }
    if frame < first {
        return (0, false);
    }
    let last_index = keys.len() - 1;
    let last = keys[last_index].frame;
    if is_eqt(frame, last, threshold) {
        return (last_index, true);
    }
    if frame > last {
        return (keys.len(), false);
    }

    let mut start: isize = 0;
    let mut end: isize = keys.len() as isize;
    while start <= end {
        let mid = start + (end - start) / 2;
        if mid < 0 || mid as usize >= keys.len() {
            break;
        }
        let midfra = keys[mid as usize].frame;
        if is_eqt(frame, midfra, threshold) {
            return (mid as usize, true);
        }
        if frame > midfra {
            start = mid + 1;
        } else {
            end = mid - 1;
        }
    }
    (start.max(0) as usize, false)
}

fn eval_bezier_segment(prev: &Keyframe, next: &Keyframe, evaltime: f32) -> f32 {
    let v1 = [prev.frame, prev.value];
    let mut v2 = prev.handle_right;
    let mut v3 = next.handle_left;
    let v4 = [next.frame, next.value];

    if (v1[1] - v4[1]).abs() < f32::EPSILON
        && (v2[1] - v3[1]).abs() < f32::EPSILON
        && (v3[1] - v4[1]).abs() < f32::EPSILON
    {
        return v1[1];
    }

    correct_bezpart(v1, &mut v2, &mut v3, v4);
    let Some(root) = findzero(evaltime, v1[0], v2[0], v3[0], v4[0]) else {
        return 0.0;
    };
    berekeny(v1[1], v2[1], v3[1], v4[1], root)
}

/// Port of `BKE_fcurve_correct_bezpart()`.
fn correct_bezpart(v1: [f32; 2], v2: &mut [f32; 2], v3: &mut [f32; 2], v4: [f32; 2]) {
    let h1 = [v1[0] - v2[0], v1[1] - v2[1]];
    let h2 = [v4[0] - v3[0], v4[1] - v3[1]];

    let len = v4[0] - v1[0];
    let len1 = h1[0].abs();
    let len2 = h2[0].abs();

    if (len1 + len2) == 0.0 {
        return;
    }

    if len1 > len {
        let fac = len / len1;
        v2[0] = v1[0] - fac * h1[0];
        v2[1] = v1[1] - fac * h1[1];
    }
    if len2 > len {
        let fac = len / len2;
        v3[0] = v4[0] - fac * h2[0];
        v3[1] = v4[1] - fac * h2[1];
    }
}

fn sqrt3d(d: f64) -> f64 {
    if d == 0.0 {
        return 0.0;
    }
    if d < 0.0 {
        return -(((-d).ln() / 3.0).exp());
    }
    (d.ln() / 3.0).exp()
}

fn valid_root(root: f32) -> Option<f32> {
    const SMALL: f32 = -1.0e-10;
    if (SMALL..=1.000001).contains(&root) {
        Some(root)
    } else {
        None
    }
}

/// Port of `solve_cubic()`, returning the first in-range root in the same order
/// as the reference implementation.
fn solve_cubic(c0: f64, c1: f64, c2: f64, c3: f64) -> Option<f32> {
    if c3 != 0.0 {
        let mut a = c2 / c3;
        let b = c1 / c3;
        let c = c0 / c3;
        a /= 3.0;

        let p = b / 3.0 - a * a;
        let q = (2.0 * a * a * a - a * b + c) / 2.0;
        let d = q * q + p * p * p;

        if d > 0.0 {
            let t = d.sqrt();
            return valid_root((sqrt3d(-q + t) + sqrt3d(-q - t) - a) as f32);
        }

        if d == 0.0 {
            let t = sqrt3d(-q);
            if let Some(root) = valid_root((2.0 * t - a) as f32) {
                return Some(root);
            }
            return valid_root((-t - a) as f32);
        }

        let phi = (-q / (-(p * p * p)).sqrt()).acos();
        let t = (-p).sqrt();
        let cos_phi = (phi / 3.0).cos();
        let sin_phi = (3.0 - 3.0 * cos_phi * cos_phi).sqrt();
        if let Some(root) = valid_root((2.0 * t * cos_phi - a) as f32) {
            return Some(root);
        }
        if let Some(root) = valid_root((-t * (cos_phi + sin_phi) - a) as f32) {
            return Some(root);
        }
        return valid_root((-t * (cos_phi - sin_phi) - a) as f32);
    }

    let a = c2;
    let b = c1;
    let c = c0;

    if a != 0.0 {
        let disc = b * b - 4.0 * a * c;
        if disc > 0.0 {
            let p = disc.sqrt();
            if let Some(root) = valid_root(((-b - p) / (2.0 * a)) as f32) {
                return Some(root);
            }
            return valid_root(((-b + p) / (2.0 * a)) as f32);
        }
        if disc == 0.0 {
            return valid_root((-b / (2.0 * a)) as f32);
        }
        return None;
    }

    if b != 0.0 {
        return valid_root((-c / b) as f32);
    }
    if c == 0.0 {
        return Some(0.0);
    }
    None
}

/// Port of `findzero()`.
fn findzero(x: f32, q0: f32, q1: f32, q2: f32, q3: f32) -> Option<f32> {
    let c0 = (q0 - x) as f64;
    let c1 = (3.0f32 * (q1 - q0)) as f64;
    let c2 = (3.0f32 * (q0 - 2.0f32 * q1 + q2)) as f64;
    let c3 = (q3 - q0 + 3.0f32 * (q1 - q2)) as f64;
    solve_cubic(c0, c1, c2, c3)
}

/// Port of `berekeny()`.
fn berekeny(f1: f32, f2: f32, f3: f32, f4: f32, t: f32) -> f32 {
    let c0 = f1;
    let c1 = 3.0 * (f2 - f1);
    let c2 = 3.0 * (f1 - 2.0 * f2 + f3);
    let c3 = f4 - f1 + 3.0 * (f2 - f3);
    c0 + t * c1 + t * t * c2 + t * t * t * c3
}

fn eval_samples(keys: &[Keyframe], evaltime: f32) -> f32 {
    let first = &keys[0];
    let last = &keys[keys.len() - 1];
    if first.frame >= evaltime {
        return first.value;
    }
    if last.frame <= evaltime {
        return last.value;
    }

    let t = (evaltime - evaltime.floor()).abs();
    // Widen before subtraction: finite f32 endpoints can span more than
    // the entire signed integer range on malformed sample grids.
    let offset = f64::from(evaltime.trunc()) - f64::from(first.frame.trunc());
    let index = offset.clamp(0., (keys.len() - 1) as f64) as usize;
    let point = &keys[index];

    if t != 0.0 && t < 1.0 {
        let next = &keys[(index + 1).min(keys.len() - 1)];
        let fac = 1.0 - t;
        fac * point.value + (1.0 - fac) * next.value
    } else {
        point.value
    }
}

fn trunc_is_odd(value: f64) -> bool {
    let truncated = value.trunc();
    (truncated % 2.0) != 0.0
}

fn cycles_time(curve: &FCurve, keys: &[Keyframe], mut evaltime: f32) -> (f32, f32) {
    let Some(cycles) = curve.cycles.as_ref() else {
        return (evaltime, 0.0);
    };
    const FMODIFIER_FLAG_RANGERESTRICT: i32 = 1 << 4;
    const FMODIFIER_FLAG_USEINFLUENCE: i32 = 1 << 5;
    if cycles.flag & FMODIFIER_FLAG_RANGERESTRICT != 0
        && !(cycles.sfra <= evaltime && evaltime <= cycles.efra)
    {
        return (evaltime, 0.0);
    }
    let orig_time = evaltime;
    let first = &keys[0];
    let last = &keys[keys.len() - 1];

    let (side, mode, cycle_count, ofs) = if evaltime < first.frame && cycles.before_mode != 0 {
        (-1, cycles.before_mode, cycles.before_cycles, first.frame)
    } else if evaltime > last.frame && cycles.after_mode != 0 {
        (1, cycles.after_mode, cycles.after_cycles, last.frame)
    } else {
        return (evaltime, 0.0);
    };
    let cycdx = last.frame - first.frame;
    let cycdy = last.value - first.value;
    if cycdx == 0.0 {
        return (evaltime, 0.0);
    }

    let cycle = side as f64 * (evaltime as f64 - ofs as f64) / cycdx as f64;
    let diff = evaltime - ofs;
    let cyct = ((diff as f64) % (cycdx as f64)) as f32;

    if cycle_count != 0 && cycle > cycle_count as f64 {
        return (evaltime, 0.0);
    }

    let mut cycyofs = 0.0f32;
    if mode == FCM_EXTRAPOLATE_CYCLIC_OFFSET {
        cycyofs = if side < 0 {
            (diff / cycdx).floor()
        } else {
            (diff / cycdx).ceil()
        };
        cycyofs *= cycdy;
    }

    if cyct == 0.0 {
        evaltime = if side == 1 { last.frame } else { first.frame };
        if mode == FCM_EXTRAPOLATE_MIRROR && trunc_is_odd(cycle) {
            evaltime = if side == 1 { first.frame } else { last.frame };
        }
    } else if mode == FCM_EXTRAPOLATE_MIRROR && trunc_is_odd(cycle + 1.0) {
        if side < 0 {
            evaltime = first.frame - cyct;
        } else {
            evaltime = last.frame - cyct;
        }
    } else {
        evaltime = first.frame + cyct;
    }
    if evaltime < first.frame {
        evaltime += cycdx;
    }

    let mut y_offset = if mode == FCM_EXTRAPOLATE_CYCLIC_OFFSET {
        cycyofs
    } else {
        0.0
    };
    let mut inf = if cycles.flag & FMODIFIER_FLAG_USEINFLUENCE != 0 {
        cycles.influence.clamp(0.0, 1.0)
    } else {
        1.0
    };
    if cycles.flag & FMODIFIER_FLAG_RANGERESTRICT != 0 {
        if cycles.blendin > 0.0 && orig_time - cycles.sfra < cycles.blendin {
            inf *= ((orig_time - cycles.sfra) / cycles.blendin).clamp(0.0, 1.0);
        } else if cycles.blendout > 0.0 && cycles.efra - orig_time < cycles.blendout {
            inf *= ((cycles.efra - orig_time) / cycles.blendout).clamp(0.0, 1.0);
        }
    }
    if inf < 1.0 {
        evaltime = inf * evaltime + (1.0 - inf) * orig_time;
        y_offset *= inf;
    }
    (evaltime, y_offset)
}

// ---------------------------------------------------------------------------
// Robert Penner easing equations, matching `blenlib/intern/easing.cc`.
// ---------------------------------------------------------------------------

fn ease_linear(time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    change * time / duration + begin
}

fn ease_back_in(time: f32, begin: f32, change: f32, duration: f32, overshoot: f32) -> f32 {
    let time = time / duration;
    change * time * time * ((overshoot + 1.0) * time - overshoot) + begin
}

fn ease_back_out(time: f32, begin: f32, change: f32, duration: f32, overshoot: f32) -> f32 {
    let time = time / duration - 1.0;
    change * (time * time * ((overshoot + 1.0) * time + overshoot) + 1.0) + begin
}

fn ease_back_in_out(time: f32, begin: f32, change: f32, duration: f32, overshoot: f32) -> f32 {
    let overshoot = overshoot * 1.525;
    let mut time = time / (duration / 2.0);
    if time < 1.0 {
        return change / 2.0 * (time * time * ((overshoot + 1.0) * time - overshoot)) + begin;
    }
    time -= 2.0;
    change / 2.0 * (time * time * ((overshoot + 1.0) * time + overshoot) + 2.0) + begin
}

fn ease_bounce_out(time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    let mut time = time / duration;
    if time < (1.0 / 2.75) {
        return change * (7.5625 * time * time) + begin;
    }
    if time < (2.0 / 2.75) {
        time -= 1.5 / 2.75;
        return change * ((7.5625 * time) * time + 0.75) + begin;
    }
    if time < (2.5 / 2.75) {
        time -= 2.25 / 2.75;
        return change * ((7.5625 * time) * time + 0.9375) + begin;
    }
    time -= 2.625 / 2.75;
    change * ((7.5625 * time) * time + 0.984375) + begin
}

fn ease_bounce_in(time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    change - ease_bounce_out(duration - time, 0.0, change, duration) + begin
}

fn ease_bounce_in_out(time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    if time < duration / 2.0 {
        ease_bounce_in(time * 2.0, 0.0, change, duration) * 0.5 + begin
    } else {
        ease_bounce_out(time * 2.0 - duration, 0.0, change, duration) * 0.5 + change * 0.5 + begin
    }
}

fn ease_circ_in(time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    let time = time / duration;
    -change * ((1.0 - time * time).sqrt() - 1.0) + begin
}

fn ease_circ_out(time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    let time = time / duration - 1.0;
    change * (1.0 - time * time).sqrt() + begin
}

fn ease_circ_in_out(time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    let mut time = time / (duration / 2.0);
    if time < 1.0 {
        return -change / 2.0 * ((1.0 - time * time).sqrt() - 1.0) + begin;
    }
    time -= 2.0;
    change / 2.0 * ((1.0 - time * time).sqrt() + 1.0) + begin
}

fn ease_cubic_in(time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    let time = time / duration;
    change * time * time * time + begin
}

fn ease_cubic_out(time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    let time = time / duration - 1.0;
    change * (time * time * time + 1.0) + begin
}

fn ease_cubic_in_out(time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    let mut time = time / (duration / 2.0);
    if time < 1.0 {
        return change / 2.0 * time * time * time + begin;
    }
    time -= 2.0;
    change / 2.0 * (time * time * time + 2.0) + begin
}

fn elastic_blend(time: f32, change: f32, duration: f32, amplitude: f32, s: f32, f: f32) -> f32 {
    let mut f = f;
    if change != 0.0 {
        let t = s.abs();
        if amplitude != 0.0 {
            f *= amplitude / change.abs();
        } else {
            f = 0.0;
        }
        let scaled = (time * duration).abs();
        if scaled < t {
            let l = scaled / t;
            f = (f * l) + (1.0 - l);
        }
    }
    f
}

fn ease_elastic_in(
    time: f32,
    begin: f32,
    change: f32,
    duration: f32,
    mut amplitude: f32,
    mut period: f32,
) -> f32 {
    if time == 0.0 {
        return begin;
    }
    let mut time = time / duration;
    if time == 1.0 {
        return begin + change;
    }
    time -= 1.0;
    if period == 0.0 {
        period = duration * 0.3;
    }
    let mut f = 1.0f32;
    let s;
    if amplitude == 0.0 || amplitude < change.abs() {
        s = period / 4.0;
        f = elastic_blend(time, change, duration, amplitude, s, f);
        amplitude = change;
    } else {
        s = period / (2.0 * PI) * (change / amplitude).asin();
    }
    (-f * (amplitude
        * 2.0f32.powf(10.0 * time)
        * ((time * duration - s) * (2.0 * PI) / period).sin()))
        + begin
}

fn ease_elastic_out(
    time: f32,
    begin: f32,
    change: f32,
    duration: f32,
    mut amplitude: f32,
    mut period: f32,
) -> f32 {
    if time == 0.0 {
        return begin;
    }
    let mut time = time / duration;
    if time == 1.0 {
        return begin + change;
    }
    time = -time;
    if period == 0.0 {
        period = duration * 0.3;
    }
    let mut f = 1.0f32;
    let s;
    if amplitude == 0.0 || amplitude < change.abs() {
        s = period / 4.0;
        f = elastic_blend(time, change, duration, amplitude, s, f);
        amplitude = change;
    } else {
        s = period / (2.0 * PI) * (change / amplitude).asin();
    }
    (f * (amplitude
        * 2.0f32.powf(10.0 * time)
        * ((time * duration - s) * (2.0 * PI) / period).sin()))
        + change
        + begin
}

fn ease_elastic_in_out(
    time: f32,
    begin: f32,
    change: f32,
    duration: f32,
    mut amplitude: f32,
    mut period: f32,
) -> f32 {
    if time == 0.0 {
        return begin;
    }
    let mut time = time / (duration / 2.0);
    if time == 2.0 {
        return begin + change;
    }
    time -= 1.0;
    if period == 0.0 {
        period = duration * (0.3 * 1.5);
    }
    let mut f = 1.0f32;
    let s;
    if amplitude == 0.0 || amplitude < change.abs() {
        s = period / 4.0;
        f = elastic_blend(time, change, duration, amplitude, s, f);
        amplitude = change;
    } else {
        s = period / (2.0 * PI) * (change / amplitude).asin();
    }
    if time < 0.0 {
        f *= -0.5;
        return (f
            * (amplitude
                * 2.0f32.powf(10.0 * time)
                * ((time * duration - s) * (2.0 * PI) / period).sin()))
            + begin;
    }
    time = -time;
    f *= 0.5;
    (f * (amplitude
        * 2.0f32.powf(10.0 * time)
        * ((time * duration - s) * (2.0 * PI) / period).sin()))
        + change
        + begin
}

const POW_MIN: f32 = 0.0009765625;
const POW_SCALE: f32 = 1.0 / (1.0 - 0.0009765625);

fn ease_expo_in(time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    if time == 0.0 {
        return begin;
    }
    change * (2.0f32.powf(10.0 * (time / duration - 1.0)) - POW_MIN) * POW_SCALE + begin
}

fn ease_expo_out(time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    if time == 0.0 {
        return begin;
    }
    change * (1.0 - (2.0f32.powf(-10.0 * time / duration) - POW_MIN) * POW_SCALE) + begin
}

fn ease_expo_in_out(time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    let duration_half = duration / 2.0;
    let change_half = change / 2.0;
    if time <= duration_half {
        ease_expo_in(time, begin, change_half, duration_half)
    } else {
        ease_expo_out(
            time - duration_half,
            begin + change_half,
            change_half,
            duration_half,
        )
    }
}

fn ease_quad_in(time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    let time = time / duration;
    change * time * time + begin
}

fn ease_quad_out(time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    let time = time / duration;
    -change * time * (time - 2.0) + begin
}

fn ease_quad_in_out(time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    let mut time = time / (duration / 2.0);
    if time < 1.0 {
        return change / 2.0 * time * time + begin;
    }
    time -= 1.0;
    -change / 2.0 * (time * (time - 2.0) - 1.0) + begin
}

fn ease_quart_in(time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    let time = time / duration;
    change * time * time * time * time + begin
}

fn ease_quart_out(time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    let time = time / duration - 1.0;
    -change * (time * time * time * time - 1.0) + begin
}

fn ease_quart_in_out(time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    let mut time = time / (duration / 2.0);
    if time < 1.0 {
        return change / 2.0 * time * time * time * time + begin;
    }
    time -= 2.0;
    -change / 2.0 * (time * time * time * time - 2.0) + begin
}

fn ease_quint_in(time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    let time = time / duration;
    change * time * time * time * time * time + begin
}

fn ease_quint_out(time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    let time = time / duration - 1.0;
    change * (time * time * time * time * time + 1.0) + begin
}

fn ease_quint_in_out(time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    let mut time = time / (duration / 2.0);
    if time < 1.0 {
        return change / 2.0 * time * time * time * time * time + begin;
    }
    time -= 2.0;
    change / 2.0 * (time * time * time * time * time + 2.0) + begin
}

fn ease_sine_in(time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    -change * (time / duration * FRAC_PI_2).cos() + change + begin
}

fn ease_sine_out(time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    change * (time / duration * FRAC_PI_2).sin() + begin
}

fn ease_sine_in_out(time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    -change / 2.0 * ((PI * time / duration).cos() - 1.0) + begin
}

#[cfg(test)]
mod tests {
    use super::*;
    use ba_data_abi::blend::rig::Cycles;

    fn key(frame: f32, value: f32, interpolation: u8) -> Keyframe {
        Keyframe {
            frame,
            value,
            co: [frame, value],
            handle_left: [frame, value],
            handle_right: [frame, value],
            interpolation,
            handle_left_type: 0,
            handle_right_type: 0,
            easing: 0,
            sampled: false,
            back: 0.0,
            amplitude: 0.0,
            period: 0.0,
        }
    }

    fn curve(keys: Vec<Keyframe>) -> FCurve {
        FCurve {
            keyframes: keys,
            ..FCurve::default()
        }
    }

    fn sample(frame: f32, value: f32) -> Keyframe {
        let mut point = key(frame, value, 0);
        point.sampled = true;
        point
    }

    fn close(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() <= 1.0e-4,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn empty_curve_matches_blender_zero_value() {
        assert_eq!(evaluate(&curve(Vec::new()), 3.0).unwrap(), 0.0);
    }

    #[test]
    fn linear_interpolation_and_extrapolation() {
        let mut fcu = curve(vec![
            key(0.0, 0.0, BEZT_IPO_LIN),
            key(10.0, 20.0, BEZT_IPO_LIN),
        ]);
        close(evaluate(&fcu, 5.0).unwrap(), 10.0);
        close(evaluate(&fcu, -4.0).unwrap(), 0.0);
        close(evaluate(&fcu, 14.0).unwrap(), 20.0);

        fcu.extend = 1;
        close(evaluate(&fcu, -5.0).unwrap(), -10.0);
        close(evaluate(&fcu, 15.0).unwrap(), 30.0);

        let mut single = curve(vec![key(5.0, 7.0, BEZT_IPO_LIN)]);
        single.extend = 1;
        close(evaluate(&single, -10.0).unwrap(), 7.0);
        close(evaluate(&single, 20.0).unwrap(), 7.0);
    }

    #[test]
    fn bezier_extrapolation_uses_endpoint_handles() {
        let mut left = key(0.0, 0.0, BEZT_IPO_BEZ);
        left.handle_left = [-2.0, -4.0];
        left.handle_right = [2.0, 4.0];
        let mut right = key(10.0, 10.0, BEZT_IPO_BEZ);
        right.handle_left = [8.0, 6.0];
        right.handle_right = [12.0, 14.0];
        let mut fcu = curve(vec![left, right]);
        fcu.extend = 1;
        close(evaluate(&fcu, -2.0).unwrap(), -4.0);
        close(evaluate(&fcu, 12.0).unwrap(), 14.0);
    }

    #[test]
    fn bezier_time_solving_flat_handles_and_clamping() {
        let mut left = key(0.0, 0.0, BEZT_IPO_BEZ);
        left.handle_right = [0.0, 10.0];
        let mut right = key(10.0, 10.0, BEZT_IPO_BEZ);
        right.handle_left = [0.0, 10.0];
        let fcu = curve(vec![left, right]);
        // x(t) = 10 t^3, y(t) = 10 (1 - (1-t)^3); t = 0.5.
        close(evaluate(&fcu, 1.25).unwrap(), 8.75);

        let mut flat_left = key(0.0, 5.0, BEZT_IPO_BEZ);
        flat_left.handle_right = [3.0, 5.0];
        let mut flat_right = key(10.0, 5.0, BEZT_IPO_BEZ);
        flat_right.handle_left = [7.0, 5.0];
        let flat = curve(vec![flat_left, flat_right]);
        close(evaluate(&flat, 4.5).unwrap(), 5.0);

        let mut overlap_left = key(0.0, 0.0, BEZT_IPO_BEZ);
        overlap_left.handle_right = [20.0, 20.0];
        let mut overlap_right = key(10.0, 10.0, BEZT_IPO_BEZ);
        overlap_right.handle_left = [-10.0, -10.0];
        let overlap = curve(vec![overlap_left, overlap_right]);
        close(evaluate(&overlap, 5.0).unwrap(), 5.0);
    }

    #[test]
    fn sampled_points_linearly_interpolate_and_clamp() {
        let extreme = curve(vec![sample(-1e20, 1.), sample(1., 2.)]);
        close(evaluate(&extreme, 0.).unwrap(), 2.);
        let fcu = curve(vec![sample(0.0, 0.0), sample(1.0, 10.0), sample(2.0, 20.0)]);
        close(evaluate(&fcu, -1.0).unwrap(), 0.0);
        close(evaluate(&fcu, 1.5).unwrap(), 15.0);
        close(evaluate(&fcu, 5.0).unwrap(), 20.0);
    }

    #[test]
    fn cycles_modifier_modes_and_counts() {
        let keys = || vec![key(0.0, 0.0, BEZT_IPO_LIN), key(10.0, 10.0, BEZT_IPO_LIN)];

        let mut cyclic = curve(keys());
        cyclic.cycles = Some(Cycles {
            before_mode: 1,
            after_mode: 1,
            before_cycles: 0,
            after_cycles: 0,
            ..Default::default()
        });
        close(evaluate(&cyclic, 15.0).unwrap(), 5.0);
        close(evaluate(&cyclic, -3.0).unwrap(), 7.0);

        let mut offset = curve(keys());
        offset.cycles = Some(Cycles {
            before_mode: 2,
            after_mode: 2,
            before_cycles: 0,
            after_cycles: 0,
            ..Default::default()
        });
        close(evaluate(&offset, 15.0).unwrap(), 15.0);
        close(evaluate(&offset, -3.0).unwrap(), -3.0);

        let mut mirror = curve(keys());
        mirror.cycles = Some(Cycles {
            before_mode: 3,
            after_mode: 3,
            before_cycles: 0,
            after_cycles: 0,
            ..Default::default()
        });
        close(evaluate(&mirror, 12.0).unwrap(), 8.0);
        close(evaluate(&mirror, -3.0).unwrap(), 3.0);
        close(evaluate(&mirror, -12.0).unwrap(), 8.0);

        let mut limited = curve(keys());
        limited.cycles = Some(Cycles {
            before_mode: 1,
            after_mode: 1,
            before_cycles: 1,
            after_cycles: 1,
            ..Default::default()
        });
        close(evaluate(&limited, 15.0).unwrap(), 5.0);
        close(evaluate(&limited, 21.0).unwrap(), 10.0);

        let mut sampled = curve(vec![sample(0.0, 0.0), sample(1.0, 10.0), sample(2.0, 20.0)]);
        sampled.cycles = Some(Cycles {
            before_mode: 0,
            after_mode: 2,
            before_cycles: 0,
            after_cycles: 0,
            ..Default::default()
        });
        close(evaluate(&sampled, 3.5).unwrap(), 35.0);
        close(evaluate(&sampled, -1.0).unwrap(), 0.0);
    }

    #[test]
    fn modifier_off_flag_disables_cycles() {
        let mut fcu = curve(vec![
            key(0.0, 0.0, BEZT_IPO_LIN),
            key(10.0, 10.0, BEZT_IPO_LIN),
        ]);
        fcu.cycles = Some(Cycles {
            before_mode: 1,
            after_mode: 1,
            before_cycles: 0,
            after_cycles: 0,
            ..Default::default()
        });
        close(evaluate(&fcu, 15.0).unwrap(), 5.0);
        fcu.flag = FCURVE_MOD_OFF;
        close(evaluate(&fcu, 15.0).unwrap(), 10.0);
    }

    #[test]
    fn easing_types_directions_and_parameters() {
        let eval = |ipo: u8, easing: u8, frame: f32| -> f32 {
            let mut prev = key(0.0, 0.0, ipo);
            let mut next = key(10.0, 10.0, ipo);
            prev.easing = easing;
            prev.back = 2.0;
            next.easing = easing;
            next.back = 2.0;
            evaluate(&curve(vec![prev, next]), frame).unwrap()
        };

        close(eval(BEZT_IPO_QUAD, BEZT_IPO_EASE_IN, 5.0), 2.5);
        close(eval(BEZT_IPO_QUAD, BEZT_IPO_EASE_OUT, 5.0), 7.5);
        close(eval(BEZT_IPO_QUAD, BEZT_IPO_EASE_IN_OUT, 5.0), 5.0);
        close(eval(BEZT_IPO_CUBIC, BEZT_IPO_EASE_IN, 5.0), 1.25);
        close(eval(BEZT_IPO_CUBIC, BEZT_IPO_EASE_OUT, 5.0), 8.75);
        close(eval(BEZT_IPO_QUART, BEZT_IPO_EASE_IN, 5.0), 0.625);
        close(eval(BEZT_IPO_QUINT, BEZT_IPO_EASE_IN, 5.0), 0.3125);
        close(eval(BEZT_IPO_QUAD, BEZT_IPO_EASE_IN, 0.0), 0.0);
        close(eval(BEZT_IPO_QUAD, BEZT_IPO_EASE_OUT, 10.0), 10.0);
        close(
            eval(BEZT_IPO_SINE, BEZT_IPO_EASE_IN, 5.0),
            10.0 - 10.0 * (FRAC_PI_2 / 2.0).cos(),
        );
        close(
            eval(BEZT_IPO_SINE, BEZT_IPO_EASE_OUT, 5.0),
            10.0 * (FRAC_PI_2 / 2.0).sin(),
        );
        close(
            eval(BEZT_IPO_CIRC, BEZT_IPO_EASE_IN, 5.0),
            10.0 * (1.0 - (1.0_f32 - 0.25).sqrt()),
        );
        close(
            eval(BEZT_IPO_EXPO, BEZT_IPO_EASE_IN, 5.0),
            10.0 * (2.0f32.powf(-5.0) - POW_MIN) * POW_SCALE,
        );
        close(
            eval(BEZT_IPO_EXPO, BEZT_IPO_EASE_OUT, 5.0),
            10.0 * (1.0 - (2.0f32.powf(-5.0) - POW_MIN) * POW_SCALE),
        );
        close(eval(BEZT_IPO_BACK, BEZT_IPO_EASE_OUT, 5.0), 11.25);

        for ipo in [
            BEZT_IPO_BACK,
            BEZT_IPO_BOUNCE,
            BEZT_IPO_CIRC,
            BEZT_IPO_CUBIC,
            BEZT_IPO_ELASTIC,
            BEZT_IPO_EXPO,
            BEZT_IPO_QUAD,
            BEZT_IPO_QUART,
            BEZT_IPO_QUINT,
            BEZT_IPO_SINE,
        ] {
            let default_dir = if matches!(ipo, BEZT_IPO_BACK | BEZT_IPO_BOUNCE | BEZT_IPO_ELASTIC) {
                BEZT_IPO_EASE_OUT
            } else {
                BEZT_IPO_EASE_IN
            };
            close(eval(ipo, 0, 2.5), eval(ipo, default_dir, 2.5));
            for easing in [1, 2, 3] {
                assert!(eval(ipo, easing, 2.5).is_finite());
                assert!(eval(ipo, easing, 7.5).is_finite());
            }
        }

        let mut elastic = curve(vec![
            key(0.0, 0.0, BEZT_IPO_ELASTIC),
            key(10.0, 10.0, BEZT_IPO_ELASTIC),
        ]);
        for key in &mut elastic.keyframes {
            key.amplitude = 15.0;
            key.period = 7.0;
        }
        for frame in [0.0, 2.5, 5.0, 7.5, 10.0] {
            assert!(evaluate(&elastic, frame).unwrap().is_finite());
        }
        for easing in [BEZT_IPO_EASE_IN, BEZT_IPO_EASE_OUT, BEZT_IPO_EASE_IN_OUT] {
            for key in &mut elastic.keyframes {
                key.easing = easing;
            }
            assert!(evaluate(&elastic, 4.0).unwrap().is_finite());
        }
    }

    #[test]
    fn integer_and_discrete_flags() {
        let mut fcu = curve(vec![
            key(0.0, 1.0, BEZT_IPO_LIN),
            key(10.0, 4.0, BEZT_IPO_LIN),
        ]);
        fcu.flag = FCURVE_INT_VALUES;
        close(evaluate(&fcu, 5.0).unwrap(), 3.0);

        let mut negative = curve(vec![
            key(0.0, -1.2, BEZT_IPO_LIN),
            key(10.0, -2.0, BEZT_IPO_LIN),
        ]);
        negative.flag = FCURVE_INT_VALUES;
        close(evaluate(&negative, 5.0).unwrap(), -2.0);

        let mut discrete = curve(vec![
            key(0.0, 0.0, BEZT_IPO_BEZ),
            key(10.0, 10.0, BEZT_IPO_BEZ),
        ]);
        discrete.flag = FCURVE_DISCRETE_VALUES;
        close(evaluate(&discrete, 5.0).unwrap(), 0.0);
        discrete.extend = 1;
        close(evaluate(&discrete, 15.0).unwrap(), 10.0);
    }

    #[test]
    fn rejects_invalid_inputs() {
        let fcu = curve(vec![
            key(0.0, 0.0, BEZT_IPO_LIN),
            key(10.0, 10.0, BEZT_IPO_LIN),
        ]);
        assert!(evaluate(&fcu, f32::NAN).is_err());
        assert!(
            evaluate(
                &curve(vec![
                    key(10.0, 0.0, BEZT_IPO_LIN),
                    key(0.0, 10.0, BEZT_IPO_LIN),
                ]),
                5.0
            )
            .is_err()
        );
        let mut bad = key(0.0, 0.0, BEZT_IPO_LIN);
        bad.value = f32::INFINITY;
        assert!(evaluate(&curve(vec![bad]), 0.0).is_err());
    }
}
