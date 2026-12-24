//! Pure-Rust modeling kernel (solids, sweep, bevel/fillet, extrude, SDF, rulers, model entry points).
pub mod diag;
pub mod edges;
pub mod extrude;
pub mod model;
pub mod modify;
pub mod placement;
pub mod round;
pub mod rulers;
pub mod sdf;
pub mod solids;
pub mod sweep;

use crate::{Geometry, Object};
use anyhow::{Result, ensure};
use glam::{DVec3, Vec3};
use serde_json::{Value, json};

pub(crate) fn num(v: &Value, label: &str) -> Result<f32> {
    v.as_f64()
        .map(|x| x as f32)
        .filter(|x| x.is_finite())
        .ok_or_else(|| {
            diag::err(
                "BA302",
                format!("{label} must be a finite number"),
                Some(&v.to_string()),
                "pass a finite number",
                None,
            )
        })
}

pub(crate) fn positive(v: &Value, label: &str) -> Result<f32> {
    let n = num(v, label)?;
    if n <= 0. {
        return Err(diag::err(
            "BA302",
            format!("{label} must be a positive number"),
            Some(&n.to_string()),
            "pass a number strictly greater than 0",
            None,
        ));
    }
    Ok(n)
}

pub(crate) fn count(
    v: &Value,
    default: usize,
    min: usize,
    max: usize,
    label: &str,
) -> Result<usize> {
    if v.is_null() {
        return Ok(default);
    }
    v.as_f64()
        .filter(|x| x.is_finite() && x.fract() == 0. && *x >= min as f64 && *x <= max as f64)
        .map(|x| x as usize)
        .ok_or_else(|| {
            let range = if max == usize::MAX {
                format!("an integer >= {min}")
            } else {
                format!("an integer in {min}..={max}")
            };
            diag::err(
                "BA302",
                format!("{label} must be {range}"),
                Some(&v.to_string()),
                "",
                None,
            )
        })
}

pub(crate) fn point(v: &Value, label: &str) -> Result<Vec3> {
    if let Some(obj) = v.as_object()
        && let Some(pos) = obj.get("pos")
    {
        return point(pos, label);
    }
    ensure!(
        v.as_array().is_some_and(|a| a.len() == 3),
        "error[BA302]: {label} must be [x, y, z] | got: {v}"
    );
    Ok(Vec3::new(
        num(&v[0], label)?,
        num(&v[1], label)?,
        num(&v[2], label)?,
    ))
}

pub(crate) fn flag(v: &Value, default: bool, label: &str) -> Result<bool> {
    if v.is_null() {
        return Ok(default);
    }
    v.as_bool().ok_or_else(|| {
        diag::err(
            "BA302",
            format!("{label} must be true or false"),
            Some(&v.to_string()),
            "",
            None,
        )
    })
}

pub fn bounds(g: &Geometry) -> (Vec3, Vec3) {
    g.positions.iter().map(|&p| Vec3::from_array(p)).fold(
        (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
        |(lo, hi), p| (lo.min(p), hi.max(p)),
    )
}

/// Signed distance between two axis-aligned bounding boxes (negative when overlapping).
pub fn aabb_gap(a0: Vec3, a1: Vec3, b0: Vec3, b1: Vec3) -> f32 {
    let sep = (a0 - b1).max(b0 - a1);
    let outside = sep.max(Vec3::ZERO);
    if outside.length_squared() > 0. {
        outside.length()
    } else {
        sep.max_element()
    }
}

/// Auto-orient a closed mesh outward: flip all triangles when signed volume is negative.
pub fn orient(g: &mut Geometry) {
    let Some(&p) = g.positions.first() else {
        return;
    };
    let origin = Vec3::from_array(p).as_dvec3();
    let volume: f64 = g
        .indices
        .iter()
        .map(|t| {
            let [a, b, c] =
                t.map(|i| DVec3::from(Vec3::from_array(g.positions[i as usize])) - origin);
            a.dot(b.cross(c))
        })
        .sum();
    if volume < 0. {
        for face in &mut g.indices {
            face.swap(1, 2);
        }
    }
}

/// Guard against real `u32` vertex-index and byte-size integer overflow.
pub(crate) fn check_size(verts: usize, tris: usize) -> Result<()> {
    ensure!(
        u32::try_from(verts).is_ok()
            && verts.checked_mul(std::mem::size_of::<[f32; 3]>()).is_some()
            && tris.checked_mul(std::mem::size_of::<[u32; 3]>()).is_some()
            && tris
                .checked_mul(3)
                .and_then(|c| u32::try_from(c).ok())
                .is_some(),
        "error[BA302]: mesh buffer index overflow ({verts} verts, {tris} tris)"
    );
    Ok(())
}

pub(crate) fn require_solid(geometry: Geometry, fix: &str) -> Result<Geometry> {
    check_size(geometry.positions.len(), geometry.indices.len())?;
    let obj = Object {
        geometry,
        ..Default::default()
    };
    let report = crate::topology::inspect(&obj)?;
    if report["watertight"] != true || !report["signed_volume"].as_f64().is_some_and(|v| v > 0.) {
        return Err(diag::err(
            "BA305",
            "not a closed positive-volume solid at mesh precision",
            None,
            fix,
            None,
        ));
    }
    Ok(obj.geometry)
}